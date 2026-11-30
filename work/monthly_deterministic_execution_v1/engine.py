"""Versioned execution adapter: sort turnover symbols; never edit the frozen engine."""
import ast
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/monthly_factor_search_v2/validate.py'
SOURCE_SHA='b5c6bbbfa5f4db0821f6b0dacb33a43c974cceb8a150578803eef73132cd30e4'

def install(engine):
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Frozen engine changed')
    source=raw.decode();tree=ast.parse(source)
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='trade')
    original=ast.get_source_segment(source,fn)
    before='symbols=set(old)|set(chosen)';after='symbols=sorted(set(old)|set(chosen))'
    if original.count(before)!=1:raise ValueError('Unexpected trade source')
    changed=original.replace(before,after)
    # Only a fresh, isolated engine module may be passed by the caller.
    if engine.trade.__code__.co_filename!=str(SOURCE):raise ValueError('Not an unmodified original engine instance')
    exec(compile(changed,str(Path(__file__))+'::sorted_trade','exec'),engine.__dict__)
    engine.execution_version='sorted_turnover_v1'
    return engine
