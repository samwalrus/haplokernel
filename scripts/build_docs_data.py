"""Build docs/data.js directly from canonical results/*.csv files (zero hand-patching)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "data.js"


def df_to_records(df: pd.DataFrame) -> list[dict]:
    records = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                clean[k] = None if (np.isnan(v) or np.isinf(v)) else round(float(v), 6)
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                clean[k] = bool(v)
            elif pd.isna(v):
                clean[k] = None
            else:
                clean[k] = v
        records.append(clean)
    return records


def load_rv_matrix(path: Path) -> dict:
    df = pd.read_csv(path, index_col=0)
    return {
        "rows": [str(r) for r in df.index.tolist()],
        "cols": [str(c) for c in df.columns.tolist()],
        "values": [[round(float(x), 4) for x in row] for row in df.to_numpy()],
    }


def main() -> None:
    payload = {
        "hsk_std_ablation": df_to_records(pd.read_csv(RES / "exp1_hsk_standardization_ablation.csv")),
        "rv_grid": load_rv_matrix(RES / "exp1_rv_matrix_grid.csv"),
        "rv_hier": load_rv_matrix(RES / "exp1_rv_matrix_hierarchical.csv"),
        "exp2_mean": df_to_records(pd.read_csv(RES / "exp2_multiregime_mean.csv")),
        "exp2_std": df_to_records(pd.read_csv(RES / "exp2_multiregime_std.csv")),
        "exp2_nonzero_mr": df_to_records(pd.read_csv(RES / "exp2_mr_nonzero_diagnostic.csv")) if (RES / "exp2_mr_nonzero_diagnostic.csv").exists() else [],
        "exp4": df_to_records(pd.read_csv(RES / "exp4_scalability.csv")),
        "exp4_fidelity": df_to_records(pd.read_csv(RES / "exp4_fidelity.csv")) if (RES / "exp4_fidelity.csv").exists() else [],
        "exp5": df_to_records(pd.read_csv(RES / "exp5_cm_vs_k_mean.csv")),
        "exp6": df_to_records(pd.read_csv(RES / "exp6_wholegenome_1kg_hgdp.csv")),
        "exp6_oos": df_to_records(pd.read_csv(RES / "exp6_oos_transfer.csv")),
        "exp6_ablation": df_to_records(pd.read_csv(RES / "exp6_global_mincount_ablation.csv")),
        "switch_error": df_to_records(pd.read_csv(RES / "mvp_switch_error.csv")),
        "geo_maps": json.loads((RES / "geo_map_explorer.json").read_text()) if (RES / "geo_map_explorer.json").exists() else None,
    }
    OUT.write_text("window.HAPLOKERNEL_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
