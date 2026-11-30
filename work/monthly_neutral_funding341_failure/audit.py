"""One-path reproducibility investigation, separate from failed341 validation.

Only synthetic/declare/capture commands write this audit directory. A declared
capture runs the frozen incumbent cost path once, saves all outputs and reports
every exact difference. It neither reopens341 nor changes acceptance tolerances.
"""
from copy import deepcopy
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import struct
import sys

ROOT=Path(__file__).resolve().parents[2]
WORK='work/monthly_neutral_funding341_failure'
SOURCE='outputs/monthly_neutral_funding341'
SOURCE_PLAN_SHA='2623ae5b829efb817d878fde9f0d8cfebb7a3b3522519af93c7b53ea5ed23a6c'
RUNNER='work/monthly_neutral_funding341/runner.py'
RUNNER_SHA='d3675001dbde09348eef261d2d8d6874829496bbfee6cdc5d76dc4815ab27e66'
ROOT_ATTEMPT_SHA='9eb81d244dc4123bb40124075e8c58c0354aff11580f282588444ebeae976746'
REFERENCE='outputs/monthly_volume_path340'
ROLE='incumbent_local67'
EXECUTION='next_open_cost'
KINDS=('DAILY','TRADES','HOLDINGS','DAILY_POSITIONS')
SCOPE=dict(role=ROLE,path=EXECUTION,execution='open',cost_per_side=.0005,
    actual_path_replays=1,new_orders=0,new_features=0,new_model_fits=0,parameter_search=False,
    original_failed_memory_recoverable=False,diagnostic_only=True,validates_failed341=False,
    reference_acceptance_tolerance_added=False,comparison='Every field; exact native structure and float values/bit patterns',
    full_path_slices=5,exports=4,central_modified=False,observers_modified=False)
CAPTURE_FILES={'PATH.json',*(k+'.json' for k in KINDS),'DIFF.json','CAPTURE_CONTEXT.json'}


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def path(name):
    p=Path(name);q=p if p.is_absolute() else ROOT/p
    require('..' not in p.parts and q.resolve().is_relative_to(ROOT.resolve()),'Research-root path only')
    require(not any(x.is_symlink() for x in (q,*q.parents)),'No symlinks')
    return q


def read(name):return json.loads(path(name).read_bytes())
def now():return datetime.now(timezone.utc).isoformat()
def codes():return {WORK+'/'+n:sha(path(WORK+'/'+n)) for n in ('audit.py','test_audit.py')}
def jd(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(name,value):
    p=path(name);require(p.is_relative_to(path(WORK)),'Only separate audit writes')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')


def frozen_runner():
    require(sha(path(RUNNER))==RUNNER_SHA,'Frozen341 runner changed')
    spec=importlib.util.spec_from_file_location('funding341_failure_frozen_runner',path(RUNNER))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def _ordered_float(x):
    bits=struct.unpack('>Q',struct.pack('>d',x))[0]
    return ~bits & ((1<<64)-1) if bits>>63 else bits | (1<<63)


def numeric_detail(a,b):
    require(type(a) is type(b) and type(a) in (int,float),'Same native numeric types')
    if type(a) is float:
        require(math.isfinite(a) and math.isfinite(b),'Finite compared floats')
        return dict(actual=a,reference=b,actual_repr=repr(a),reference_repr=repr(b),
            actual_hex=a.hex(),reference_hex=b.hex(),signed_difference=a-b,
            absolute_difference=abs(a-b),ulp_distance=abs(_ordered_float(a)-_ordered_float(b)))
    return dict(actual=a,reference=b,actual_repr=repr(a),reference_repr=repr(b),
        actual_hex=None,reference_hex=None,signed_difference=a-b,absolute_difference=abs(a-b),ulp_distance=None)


def compare(actual,reference):
    """No excluded fields, numeric tolerances, summaries-as-substitutes or samples."""
    differences=[];counts=dict(visited_nodes=0,numeric_fields=0,float_fields=0,nonnumeric_fields=0,
        numeric_differences=0,structural_or_nonnumeric_differences=0,float_bit_only_differences=0)
    def structural(p,kind,a,b):
        counts['structural_or_nonnumeric_differences']+=1
        differences.append(dict(path=p,kind=kind,actual=a,reference=b))
    def walk(a,b,p):
        counts['visited_nodes']+=1
        if type(a) is not type(b):
            structural(p,'native_type',dict(type=type(a).__name__,value=a),dict(type=type(b).__name__,value=b));return
        if type(a) is dict:
            if a.keys()!=b.keys():structural(p,'dictionary_keys',sorted(a),sorted(b))
            for k in sorted(a.keys() & b.keys()):walk(a[k],b[k],p+'/'+str(k))
            # Preserve complete unmatched subtrees; do not silently discard fields.
            for k in sorted(a.keys()-b.keys()):structural(p+'/'+str(k),'unexpected_field',a[k],None)
            for k in sorted(b.keys()-a.keys()):structural(p+'/'+str(k),'missing_field',None,b[k])
        elif type(a) is list:
            if len(a)!=len(b):structural(p,'list_length',len(a),len(b))
            for i,(aa,bb) in enumerate(zip(a,b)):walk(aa,bb,p+'/'+str(i))
            for i in range(len(b),len(a)):structural(p+'/'+str(i),'unexpected_list_item',a[i],None)
            for i in range(len(a),len(b)):structural(p+'/'+str(i),'missing_list_item',None,b[i])
        elif type(a) in (float,int):
            counts['numeric_fields']+=1
            if type(a) is float:
                counts['float_fields']+=1;require(math.isfinite(a) and math.isfinite(b),'Nonfinite at '+p)
            if a!=b or (type(a) is float and a.hex()!=b.hex()):
                bit_only=a==b;counts['numeric_differences']+=1;counts['float_bit_only_differences']+=int(bit_only)
                differences.append(dict(path=p,kind='numeric',bit_only=bit_only,**numeric_detail(a,b)))
        else:
            require(type(a) in (str,bool,type(None)),'Native JSON only at '+p)
            counts['nonnumeric_fields']+=1
            if a!=b:structural(p,'nonnumeric_value',a,b)
    walk(actual,reference,'')
    return dict(schema='full_exact_recursive_comparison_v1',counts=counts,differences=differences,
        all_fields_compared=True,non_numeric_structure_exact=counts['structural_or_nonnumeric_differences']==0,
        exact_numeric_values=counts['numeric_differences']==counts['float_bit_only_differences'],
        exact_float_bits_and_values=len(differences)==0,tolerance_used=False,excluded_paths=[],
        ulp_definition='Distance in monotonically ordered IEEE754 binary64 bit patterns; -0 and +0 distance1')


def trade_ordered(units,cash,prices,chosen,cost,order):
    """Synthetic-only transcription of frozen trade; explicit sum order is the sole intervention."""
    old={s:q*float(prices[s]) for s,q in units.items()};nav=cash+sum(old.values())
    require(len(order)==len(set(order)) and set(order)==set(old)|set(chosen),'Exact turnover symbol permutation')
    require(nav>0 and all(math.isfinite(prices[s]) and prices[s]>0 for s in order),'Positive synthetic prices/nav')
    n=len(chosen)
    def turnover(post):return sum(abs((post/n if s in chosen and n else 0)-old.get(s,0)) for s in order)
    lo,hi=0.,nav
    for _ in range(60):
        mid=(lo+hi)/2
        if mid+cost*turnover(mid)>nav:hi=mid
        else:lo=mid
    post=(lo+hi)/2;fee=cost*turnover(post)
    new={s:post/n/float(prices[s]) for s in chosen} if n else {};newcash=0. if n else post
    return dict(post=post,fee=fee,fee_hex=fee.hex(),post_hex=post.hex(),units=new,cash=newcash)


def synthetic_evidence():
    units={'OLD_A':1001.25,'OLD_B':87.321,'OLD_C':145.666}
    prices={'OLD_A':98.31,'OLD_B':125.37,'OLD_C':67.891,'NEW_D':187.23,'NEW_E':53.917}
    chosen=['OLD_B','NEW_D','NEW_E'];symbols=sorted(set(units)|set(chosen))
    records=[]
    for order in permutations(symbols):
        records.append(dict(turnover_iteration_order=list(order),**trade_ordered(units,0.,prices,chosen,.0005,order)))
    fees=sorted({r['fee_hex'] for r in records});posts=sorted({r['post_hex'] for r in records})
    return dict(schema='synthetic_turnover_permutation_proof_v1',synthetic_only=True,
        inputs=dict(units=units,cash=0.,prices=prices,chosen=chosen,cost=.0005),
        permutations=len(records),all_permutations_enumerated=True,records=records,
        distinct_fee_hex=fees,distinct_post_hex=posts,non_associativity_observed=len(fees)>1,
        interpretation='Unordered finite-positive turnover sums can alter fee bits; this does not recover the original failed341 values')


class Services:
    def context(self):
        require(sha(path(WORK+'/ROOT_ATTEMPT.json'))==ROOT_ATTEMPT_SHA,'Root failed-attempt evidence changed')
        root=read(WORK+'/ROOT_ATTEMPT.json');r=frozen_runner();plan=r.gate(SOURCE_PLAN_SHA)
        require(root['candidate_plan_sha256']==SOURCE_PLAN_SHA and root['full_numbers_not_persisted'] is True,'Original missing in-memory result limitation')
        require(root['central_modified'] is False and root['no_automatic_retry_of_failed_phase'] is True,'Original failed341 scope')
        inventory={str(p.relative_to(ROOT)):sha(p) for p in path(SOURCE).rglob('*') if p.is_file()}
        require(inventory==root['artifacts_sha256'] and len(inventory)==20,'All20 failed341 output bytes retained')
        r.checkpoint('prepared',SOURCE_PLAN_SHA,r.PREP_FILES);r.checkpoint('frozen',SOURCE_PLAN_SHA,r.FREEZE_FILES)
        require(not path(SOURCE+'/results/COMPLETION.json').exists(),'No accepted341 results')
        require(sha(path(WORK+'/SYNTHETIC.json'))==read(WORK+'/SYNTHETIC_RECEIPT.json')['synthetic_sha256'],'Synthetic evidence bound')
        require(read(WORK+'/SYNTHETIC_RECEIPT.json')['code_sha256']==codes(),'Synthetic proof used current code')
        pins=r.merge(plan['context']['input_sha256'],plan['code_sha256'],inventory,codes(),{
            WORK+'/ROOT_ATTEMPT.json':ROOT_ATTEMPT_SHA,WORK+'/SYNTHETIC.json':sha(path(WORK+'/SYNTHETIC.json')),
            WORK+'/SYNTHETIC_RECEIPT.json':sha(path(WORK+'/SYNTHETIC_RECEIPT.json'))})
        # The frozen341 gate above already verifies its complete source closure.
        return dict(source_plan_sha256=SOURCE_PLAN_SHA,failed_attempt_sha256=ROOT_ATTEMPT_SHA,
            source_artifacts_sha256=inventory,input_sha256=pins,central_sha256=plan['context']['central_sha256'],
            protected_manifest=plan['context']['protected_manifest'],source_bundle_sha256=plan['context']['v0_bundle_sha256'],
            source_context_sha256=jd(plan['context']),runtime=r.runtime())

    def one_path(self):
        r=frozen_runner();source_plan=r.read(SOURCE+'/PLAN.json')
        meta,orders=r.prepared(SOURCE_PLAN_SHA)
        r.json_exact(orders[ROLE],r.read(REFERENCE+'/prepared/ORDERS.json')[ROLE],'Accepted340/341 incumbent orders')
        r.json_exact(meta,r.read(REFERENCE+'/prepared/META.json'),'Accepted340/341 metadata')
        px,opening=r.Services().prices(source_plan,meta,False);api=r.outcomes();engine=api._LEGACY.replay.engine()
        row,equity,trades,holds,positions=api._LEGACY.replay.run_path(
            engine,px.copy(),opening.copy(),deepcopy(orders[ROLE]),deepcopy(meta),'open',.0005)
        row['slices']=dict(full122=row['metrics'],**api._LEGACY.replay.split_stats(engine,equity,meta))
        exports=dict(DAILY=[dict(date=str(d.date()),equity=float(v)) for d,v in equity.items()],
            TRADES=trades,HOLDINGS=holds,DAILY_POSITIONS=positions)
        return dict(PATH=row,**exports)

    def reference(self):
        row=read(REFERENCE+'/results/RESULTS.json')['arms'][ROLE][EXECUTION]
        return dict(PATH=row,**{k:read(REFERENCE+'/results/'+ROLE+'_'+EXECUTION+'_'+k+'.json') for k in KINDS})


def synthetic():
    require(not path(WORK+'/SYNTHETIC.json').exists(),'Synthetic proof is write once')
    proof=synthetic_evidence();require(proof['non_associativity_observed'],'Synthetic fee difference not demonstrated')
    write(WORK+'/SYNTHETIC.json',proof)
    receipt=dict(created_utc=now(),code_sha256=codes(),synthetic_sha256=sha(path(WORK+'/SYNTHETIC.json')),
        actual_market_arrays_read=False,actual_path_replays=0,permutations=proof['permutations'])
    write(WORK+'/SYNTHETIC_RECEIPT.json',receipt)
    return dict(status='SYNTHETIC_REPRODUCIBILITY_RISK_DEMONSTRATED',distinct_fees=len(proof['distinct_fee_hex']),
        distinct_posts=len(proof['distinct_post_hex']),receipt_sha256=sha(path(WORK+'/SYNTHETIC_RECEIPT.json')))


def declare(service=None):
    require(not path(WORK+'/DECLARE_ATTEMPT.json').exists() and not path(WORK+'/PLAN.json').exists(),'Audit declaration write once')
    write(WORK+'/DECLARE_ATTEMPT.json',dict(created_utc=now(),scope=SCOPE))
    try:
        c=codes();context=(service or Services()).context();require(codes()==c,'Code changed during declaration')
        write(WORK+'/PLAN.json',dict(schema='single_cost_path_failure_audit_v1',created_utc=now(),scope=SCOPE,
            code_sha256=c,context=context,actual_market_numeric_work_before_declaration=False))
        return dict(status='DECLARED_NO_MARKET_REPLAY',plan_sha256=sha(path(WORK+'/PLAN.json')))
    except Exception as exc:
        write(WORK+'/DECLARE_FAILURE.json',dict(failed_utc=now(),type=type(exc).__name__,error=str(exc)));raise


def gate(expected,service=None):
    require(sha(path(WORK+'/PLAN.json'))==expected,'Exact declared audit PLAN')
    p=read(WORK+'/PLAN.json');require(p['scope']==SCOPE and p['schema']=='single_cost_path_failure_audit_v1'
        and p['code_sha256']==codes(),'Declared audit scope/code changed')
    require((service or Services()).context()==p['context'],'Declared failed-source evidence changed')
    return p


def capture(expected,service=None):
    service=service or Services();folder=WORK+'/capture'
    require(not path(folder).exists(),'One captured audit attempt only, including failure')
    write(folder+'/ATTEMPT.json',dict(created_utc=now(),plan_sha256=expected))
    def artifacts():return {p.name:sha(p) for p in path(folder).iterdir() if p.is_file() and p.name not in {'FAILURE.json','COMPLETION.json'}}
    started=False
    try:
        gate(expected,service);started=True
        actual=service.one_path();require(set(actual)=={'PATH',*KINDS},'One full path and all four exports')
        for k,v in actual.items():write(folder+'/'+k+'.json',v)
        comparison=compare(actual,service.reference());write(folder+'/DIFF.json',comparison)
        write(folder+'/CAPTURE_CONTEXT.json',dict(captured_utc=now(),scope=SCOPE,source_plan_sha256=SOURCE_PLAN_SHA,
            python_hash_randomization=sys.flags.hash_randomization,python_ignore_environment=sys.flags.ignore_environment,
            original_failed341_hash_seed_known=False,original_failed341_numeric_values_available=False,
            current_process_hash_probe={s:hash(s) for s in ('OLD_A','OLD_B','OLD_C','NEW_D','NEW_E')},
            interpretation='New isolated process capture. Exact equality here cannot resolve or overwrite the prior failed341 attempt.'))
        gate(expected,service)
        got=artifacts();require(set(got)==CAPTURE_FILES|{'ATTEMPT.json'},'Complete one-path capture inventory')
        status='NEW_PROCESS_EXACT_REFERENCE_MATCH' if comparison['exact_float_bits_and_values'] else 'NEW_PROCESS_REFERENCE_DIFFERENCES_CAPTURED'
        write(folder+'/COMPLETION.json',dict(status=status,created_utc=now(),plan_sha256=expected,artifacts_sha256=got,
            capture_complete=True,diagnostic_only=True,validates_failed341=False,reference_tolerance_added=False,
            non_numeric_structure_exact=comparison['non_numeric_structure_exact'],diff_counts=comparison['counts']))
        return dict(status=status,comparison_counts=comparison['counts'],completion_sha256=sha(path(folder+'/COMPLETION.json')),
            validates_failed341=False)
    except Exception as exc:
        errors=[]
        if started:
            try:gate(expected,service)
            except Exception as audit:errors.append(dict(type=type(audit).__name__,error=str(audit)))
        write(folder+'/FAILURE.json',dict(failed_utc=now(),type=type(exc).__name__,error=str(exc),
            partial_artifacts_sha256=artifacts(),after_gate_errors=errors,validates_failed341=False));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('synthetic','declare','capture'))
    p.add_argument('--plan-sha256');args=p.parse_args()
    if args.phase=='capture':require(args.plan_sha256 is not None,'Capture requires declared audit PLAN SHA');out=capture(args.plan_sha256)
    else:require(args.plan_sha256 is None,'No PLAN SHA for this phase');out=globals()[args.phase]()
    print(json.dumps(out,sort_keys=True),flush=True)


if __name__=='__main__':main()
