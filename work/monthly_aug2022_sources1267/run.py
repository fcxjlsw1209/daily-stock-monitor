"""Rebuild the updated August 2022 ASML, AVGO and DIS boundary alternatives."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from math import isclose
from pathlib import Path
import sys

OUT = Path("outputs/monthly_aug2022_sources1267")
CONTEXT = Path("outputs/monthly_cost_replay1265")
CONTEXT_CODE = Path("work/monthly_cost_replay1265/run.py")
CAPITAL = Path("outputs/monthly_asml_avgo_capital1266")
DEEP_CODE = Path("work/monthly_deeper_boundary1186_v2/run.py")
deep_spec = importlib.util.spec_from_file_location("deep1186_for_1256", DEEP_CODE)
deep = importlib.util.module_from_spec(deep_spec)
deep_spec.loader.exec_module(deep)
CODE = Path("work/monthly_domestic_consensus1254/run.py")
spec = importlib.util.spec_from_file_location("domestic1254", CODE)
domestic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(domestic)
previous, prior, stress, policy = domestic.previous, domestic.prior, domestic.stress, domestic.policy
read, sha, select_single = domestic.read, domestic.sha, domestic.select_single
OCTOBER, APRIL, AUGUST = domestic.OCTOBER, domestic.APRIL, domestic.AUGUST
DEEP = Path("outputs/monthly_deeper_boundary1186_v2")
DAY = "2022-08-31"


def save(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def contract():
    for root in (domestic.OUT, DEEP, CONTEXT, CAPITAL):
        assert sha(root / "PLAN.json") == read(root / "RESULTS.json")["plan_sha256"]
    receipt = read(DEEP / "PREPARED.json")
    assert read(DEEP / "RESULTS.json")["prepared_sha256"] == sha(DEEP / "PREPARED.json")
    assert receipt["plan_sha256"] == sha(DEEP / "PLAN.json")
    assert all(sha(DEEP / name) == digest for name, digest in receipt["files"].items())
    assert read(CONTEXT / "RESULTS.json")["orders_sha256"] == sha(CONTEXT / "ORDERS.json")
    event, = (row for row in read(DEEP / "PLAN.json")["events"] if row["date"] == DAY)
    assert (event["removed"], event["added"]) == ("ASML", "DIS")
    assert read(CAPITAL / "RESULTS.json")["proxy_cases"]["agm_all_issued"]["avgo_lead_usd"] > 0
    files = [Path(__file__).resolve().relative_to(Path.cwd()), CODE, CONTEXT_CODE, DEEP_CODE]
    files += [root / name for root in (domestic.OUT, DEEP, CONTEXT, CAPITAL) for name in ("PLAN.json", "RESULTS.json")]
    files += [DEEP / name for name in ("PREPARED.json", *receipt["files"])]
    files += [CONTEXT / "ORDERS.json"]
    return {
        "hypothesis": "Keeping AVGO in the August alternate on the evidence of the US valuation convention may account for the difference between the original-score common and alternate regimes.",
        "design": "Start from the 1265 public-evidence scenario with January PDD, February CRM and November COST. Hold every other month fixed. Use original ASML, nearest AVGO or deeper DIS at the August 2022 boundary. Rebuild the registered deeper query panel and verify all frozen deeper orders before carrying its August row into the alternate. Replay the common original-score screen, score-averaged consensus and alternate-alone on the three fixed timing paths.",
        "gate": "Report full 70%, early53 and first88 versus the better single-pool control. Verify the old AVGO endpoint and physical prefixes. No score or weight adjustments.",
        "scope": "AVGO is the evidence-supported hypothesis against ASML for the US close convention. Amsterdam close and full membership remain unverified. DIS is a sensitivity case. All returns are historical research.",
        "event": event, "source_supported_august_issuer": "AVGO",
        "pins": {**domestic.contract()["pins"], **read(CONTEXT / "PLAN.json")["pins"],
                 **{str(path): sha(path) for path in files}},
    }


def run():
    plan = read(OUT / "PLAN.json")
    assert all(plan[key] == value for key, value in contract().items())
    middle, early = stress.middle, stress.early
    source = early.prior.stress
    runner, original, close, opening = source.study_context()
    base = middle.arrays(source.DATA)
    early_arrays = middle.arrays(source.BOUNDARY / "boundary_DATA.npz")
    middle_arrays = middle.arrays(stress.MIDDLE / "QUERY_ROWS.npz")
    middle_meta = read(stress.MIDDLE / "META.json")
    middle_indices = read(stress.MIDDLE / "PREPARED.json")["swapped_query_indices"]
    old_meta, mask, _ = source.scenario_meta(original)
    indices = [original["dates"].index(day) for day in (OCTOBER, APRIL, AUGUST)]
    assert mask[indices].all() and not mask[middle_indices].any() and len(middle_indices) == 21
    for index, inside, outsider in zip(indices, ("TSM", "PM", "CSCO"), ("HD", "CSCO", "CMCSA")):
        assert set(original["symbols"][index]) - set(old_meta["symbols"][index]) == {inside}
        assert set(old_meta["symbols"][index]) - set(original["symbols"][index]) == {outsider}
    for i in middle_indices:
        old_meta["symbols"][i] = middle_meta["symbols"][i]
    perturbed = {field: values.copy() for field, values in base.items()}
    for field, values in perturbed.items():
        values[mask] = early_arrays[field][mask]
        values[middle_indices] = middle_arrays[field]
    corrected_meta = deepcopy(old_meta)
    for index in indices:
        corrected_meta["symbols"][index] = original["symbols"][index]
    corrected = {field: values.copy() for field, values in perturbed.items()}
    for field, values in corrected.items():
        values[indices] = base[field][indices]
    model = runner.module("august1267_provider", runner.PROVIDER)._backend()[0]
    kernel = runner.module("august1267_kernel", runner.KERNEL)
    estimator = stress.load("august1267_estimator", source.ESTIMATOR)
    rule = stress.load("august1267_rule", middle.RULE.resolve())

    def capture(data, meta, n):
        cropped = source.prefix(meta, n)
        cache = kernel._cache(model, data, meta, n)
        _, slopes = estimator.build(model, cache, cropped)
        return policy.prepare_inputs(model, rule, cache, cropped, close.loc[:cropped["dates"][-1]], slopes)

    n = len(original["dates"])
    original_control, baseline = capture(base, original, n)
    assert original_control == read(middle.PRIOR / "ORDERS.json")["agree_only"]
    def restore(events):
        restored = []
        for day, (inside, outside) in events.items():
            index = original["dates"].index(day)
            assert index in middle_indices
            left, right = map(set, (original["symbols"][index], corrected_meta["symbols"][index]))
            assert left - right == {inside} and right - left == {outside}
            corrected_meta["symbols"][index] = original["symbols"][index]
            for field, values in corrected.items():
                values[index] = base[field][index]
            restored.append(index)
        return restored

    previous_pairs = read(previous.OUT / "PLAN.json")["restored_pairs"]
    restore({day: (row["incumbent"], row["nearest"]) for day, row in previous_pairs.items()})

    restore(read(domestic.OUT / "PLAN.json")["restored_pairs"])
    fixed_scenario = read(CONTEXT / "RESULTS.json")["source_supported_scenario"]
    assert fixed_scenario == "2021-11-30"
    restore({"2021-02-26": ("CRM", "PDD"), fixed_scenario: ("COST", "LLY")})
    save_prior = read(CONTEXT / "ORDERS.json")[fixed_scenario]
    old = read(CONTEXT / "RESULTS.json")["scenarios"][fixed_scenario]["paths"]
    orig_stats = read(prior.OUT / "RESULTS.json")["paths"]
    index = original["dates"].index(DAY)
    orig_names, alternate_names = map(set, (original["symbols"][index], corrected_meta["symbols"][index]))
    assert orig_names - alternate_names == {"ASML"} and alternate_names - orig_names == {"AVGO"}

    deep_meta = read(DEEP / "META.json")
    deep_dates = read(DEEP / "PREPARED.json")["coverage"]
    deep_indices = [original["dates"].index(row["date"]) for row in deep_dates]
    assert index in deep_indices
    deep_names = set(deep_meta["symbols"][index])
    assert orig_names - deep_names == {"ASML"} and deep_names - orig_names == {"DIS"}
    local, _, panel, _, original_check, tm, px, *_ = middle.rebuild.context(False)
    assert original_check == original
    deep.gate()
    deep_data = deep.prior.build_query(deep_meta, original, panel, px, local, tm, deep_indices, base)
    assert capture(deep_data, deep_meta, n)[0] == read(DEEP / "ORDERS.json")["agree_only"]
    print("Deeper DIS query verified", flush=True)

    prefixes = sorted({index, index+1, 53, 88})
    original_packs = {k: capture(base, original, k)[1] for k in prefixes}
    api = runner.outcomes()._LEGACY.replay
    engine = stress.load("august1267_engine", stress.ENGINE).install(api.engine())
    cases, all_orders = {}, {}
    for issuer, row_source, panel_meta in (("AVGO", corrected, corrected_meta),
                                           ("ASML", base, original), ("DIS", deep_data, deep_meta)):
        data = {key: value.copy() for key, value in corrected.items()}
        meta = deepcopy(corrected_meta)
        meta["symbols"][index] = panel_meta["symbols"][index]
        for key, values in data.items():
            values[index] = row_source[key][index]

        def get_orders(count, left):
            alternate, right = capture(data, meta, count)
            current = source.prefix(original, count)
            return {"corrected_alternate": alternate, "consensus": policy.merge(left, right, current),
                    "original_score_common": select_single(left, right, current),
                    "alternate_score_common": select_single(right, left, current)}

        orders = get_orders(n, baseline)
        if issuer == "AVGO":
            assert orders["original_score_common"] == save_prior["candidate"]
            assert orders["corrected_alternate"] == save_prior["alternate"]
        for k in prefixes:
            assert get_orders(k, original_packs[k]) == {key: rows[:k] for key, rows in orders.items()}
        for name, rows in orders.items():
            for row, left, right in zip(rows, original["symbols"], meta["symbols"]):
                assert len(set(row["symbols"])) == 3
                assert set(row["symbols"]) <= (set(right) if name == "corrected_alternate" else set(left) & set(right))

        paths = {}
        for label, timing, fee in stress.PATHS:
            paths[label] = {}
            for name in ("original_score_common", "corrected_alternate", "consensus"):
                rows = orders[name]
                pool = meta if name == "corrected_alternate" else original
                row, nav, *_ = api.run_path(engine, close.copy(), opening.copy(), deepcopy(rows),
                                            deepcopy(pool), timing, fee)
                stress.check_stats(nav.tolist(), row["metrics"])
                slices = api.split_stats(engine, nav, pool)
                if issuer == "AVGO" and name != "consensus":
                    ref = old[label]["candidate" if name == "original_score_common" else "alternate"]
                    assert isclose(row["metrics"]["cagr"], ref["metrics"]["cagr"], abs_tol=1e-12)
                    assert all(isclose(part["cagr"], ref["slices"][key]["cagr"], abs_tol=1e-12)
                               for key, part in slices.items())
                paths[label][name] = {"metrics": row["metrics"], "slices": slices}
        primary = paths["same_close_zero"]["original_score_common"]
        checks = {"full_at_least_70": primary["metrics"]["cagr"] >= .70}
        for key in ("early53", "first88"):
            comparator = max(orig_stats["same_close_zero"]["original"]["slices"][key]["cagr"],
                             paths["same_close_zero"]["corrected_alternate"]["slices"][key]["cagr"])
            checks[f"{key}_at_least_better_control"] = primary["slices"][key]["cagr"] + 1e-12 >= comparator
        changes = {
            name: [a["date"] for a, b in zip(orders[name], save_prior[reference])
                   if set(a["symbols"]) != set(b["symbols"])]
            for name, reference in (("original_score_common", "candidate"), ("corrected_alternate", "alternate"))
        }
        cases[issuer] = {"paths": paths, "checks": checks, "holding_changes_vs_avgo": changes,
                         "august_holdings": {key: row[index]["symbols"] for key, row in orders.items()}}
        all_orders[issuer] = orders
        print(issuer, "prefixes and replay verified", flush=True)
    save("ORDERS.json", all_orders)
    save("RESULTS.json", {"plan_sha256": sha(OUT / "PLAN.json"), "orders_sha256": sha(OUT / "ORDERS.json"),
                          "prefixes": prefixes, "cases": cases, "strict_pit_certified": False,
                          "observer_modified": False})


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        OUT.mkdir()
        save("PLAN.json", {**contract(), "registered_utc": datetime.now(timezone.utc).isoformat()})
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise ValueError("Expected register or run")
