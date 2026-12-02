"""Reconstruct the five August boundary issuer values on U.S. quote units."""
import csv
from datetime import datetime, timezone
from decimal import Decimal as D
import gzip
import hashlib
import json
from pathlib import Path
import sys

OUT = Path("outputs/monthly_aug2022_rank1268")
RANK = Path("outputs/monthly_middle_boundary_vintages1172")
BASE = Path("outputs/monthly_august2022_boundary1169")
ASML = Path("outputs/monthly_asml_avgo_capital1266")
REPLAY = Path("outputs/monthly_aug2022_sources1267")
SEC = Path("outputs/dynamic_top100/sec_coverage/DIS_shares.csv")
LOCAL = Path("outputs/index_union/execution_candidates")
ALIAS = Path("outputs/index_union/alias_resolved_inputs/close.csv.gz")
TM = Path("outputs/monthly_reconstruction_v2/foreign/sources/TM.csv")
TM_MANIFEST = Path("outputs/monthly_reconstruction_v2/foreign/ETF_MANIFEST.json")
EVENT = "2022-08-31"
EXTRACTS = {
    "DIS": {"observed": "2022-08-03", "filed": "2022-08-10", "shares": 1823057777, "ordinary_per_quote": "1",
            "source": "https://www.sec.gov/Archives/edgar/data/1744489/000174448922000161/dis-20220702.htm"},
    "AZN": {"observed": "2022-07-31", "filed": "2022-08-01", "shares": 1549489389, "ordinary_per_quote": "0.5",
            "source": "https://www.sec.gov/Archives/edgar/data/901832/000165495422010342/a4618u.htm",
            "unit_source": "https://www.sec.gov/Archives/edgar/data/901832/000110465922025720/azn-20211231xex2d1.htm"},
    "TM": {"observed": "2022-06-30", "filed": "2022-08-04", "issued": 16314987460, "treasury": 2592620246,
           "ordinary_per_quote": "10",
           "source": "https://global.toyota/pages/global_toyota/ir/financial-results/2023_1q_summary_en.pdf#page=3",
           "unit_source": "https://www.sec.gov/Archives/edgar/data/1094517/000119312522179197/d696693dex25.htm"},
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def contract():
    for root in (RANK, BASE, ASML, REPLAY):
        assert read(root / "RESULTS.json")["plan_sha256"] == sha(root / "PLAN.json")
    files = [Path(__file__).resolve().relative_to(Path.cwd()), SEC, TM, TM_MANIFEST, ALIAS]
    files += [LOCAL / f"{name}_raw.csv.gz" for name in ("DIS", "AZN")]
    files += [root / name for root in (RANK, BASE, ASML, REPLAY) for name in ("PLAN.json", "RESULTS.json")]
    return {
        "design": "Value the five archived ranks 31–35 under the same convention using cutoff-public shares and US closes, after checking foreign ADS ratios, treasury exclusions and later unit changes. Recompute the ordering with the later AVGO filing as a separate diagnostic. Link outcomes for the already-replayed entrants, without affirming other ranks or exact cutoff shares.",
        "source_extracts": EXTRACTS, "pins": {str(path): sha(path) for path in files},
    }


def quote(path, cutoff, header):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        row, = (row for row in csv.DictReader(stream) if row[header] == cutoff)
    return row


def run():
    p = read(OUT / "PLAN.json")
    assert all(p[key] == value for key, value in contract().items())
    old = read(BASE / "RESULTS.json")
    rank = read(RANK / "RESULTS.json")["dates"][EVENT]
    cutoff = old["cutoff"]
    assert rank["asof"] == cutoff
    archived = rank["covered_archived_top35"][30:35]
    assert archived == ["TM", "ASML", "AVGO", "DIS", "AZN"]
    alias = quote(ALIAS, cutoff, "")
    cent = D(".01")
    data = {}
    for name, item in EXTRACTS.items():
        assert item["observed"] <= item["filed"] < cutoff
        if name == "TM":
            assert next(r["sha256"] for r in read(TM_MANIFEST) if r["symbol"] == "TM") == sha(TM)
            close = D(quote(TM, cutoff, "Date")["Close"]).quantize(cent)
            shares = item["issued"] - item["treasury"]
        else:
            row = quote(LOCAL / f"{name}_raw.csv.gz", cutoff, "date")
            assert row["bar_valid"] == "True" and row["symbol"] == name
            factor = D(row["raw_per_signal"])
            assert factor == D(item["ordinary_per_quote"])
            close = D(row["close"]).quantize(cent)
            assert (D(alias[name]) * factor).quantize(cent) == close
            shares = item["shares"]
        if name == "DIS":
            with SEC.open(newline="") as stream:
                assert any((r["accn"], r["end"], D(r["val"]), r["filed"]) ==
                           ("0001744489-22-000161", item["observed"], shares, item["filed"])
                           for r in csv.DictReader(stream))
        cap = close * shares / D(item["ordinary_per_quote"])
        data[name] = {"shares": shares, "quote_usd": float(close), "proxy_usd": float(cap)}

    for name in ("ASML", "AVGO"):
        item = read(BASE / "PLAN.json")["source_extracts"][name]
        data[name] = {"shares": item["shares"], "quote_usd": old["historical_unit_usd_close"][name],
                      "proxy_usd": old["cutoff_eligible_proxy_usd"][name]}
    ranked = sorted(data, key=lambda name: -data[name]["proxy_usd"])
    cap_dis, cap_avgo = (D(str(data[name]["proxy_usd"])) for name in ("DIS", "AVGO"))
    later = D(str(old["avgo_later_comparison_usd"]))
    after_caps = {name: D(str(item["proxy_usd"])) for name, item in data.items()}
    after_caps["AVGO"] = later
    after_order = sorted(after_caps, key=lambda name: -after_caps[name])
    out = {}
    for entrant, row in read(REPLAY / "RESULTS.json")["cases"].items():
        result = row["paths"]["same_close_zero"]
        out[entrant] = {key: item["metrics"]["cagr"] for key, item in result.items()}
    save("RESULTS.json", {"plan_sha256": sha(OUT / "PLAN.json"), "cutoff": cutoff,
                          "archived_order": archived, "cutoff_public_proxy_order": ranked,
                          "later_avgo_only_proxy_order": after_order, "cutoff_public_proxy_caps": data,
                          "dis_lead_vs_avgo_usd": float(cap_dis - cap_avgo),
                          "dis_lead_vs_later_avgo_usd": float(cap_dis - later),
                          "avgo_additional_shares_at_tie": float((cap_dis - cap_avgo) / D(str(data["AVGO"]["quote_usd"]))),
                          "previous_entrant_replays_same_close_cagr": out,
                          "strict_pit_certified": False, "observer_modified": False})


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        OUT.mkdir()
        save("PLAN.json", {**contract(), "registered_utc": datetime.now(timezone.utc).isoformat()})
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise ValueError("Expected register or run")
