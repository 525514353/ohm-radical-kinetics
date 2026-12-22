"""Headless smoke test of the Streamlit app (streamlit.testing): default run, examples, pH/T extremes, SO4, batch."""
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def run(at, label):
    t = time.time()
    at.run(timeout=180)
    errs = [e.value for e in at.exception]
    print(f"{label:<38s} {time.time() - t:5.1f}s  exceptions={len(errs)}  errors={[e.value for e in at.error]}")
    for e in errs:
        print("   ", str(e)[:1500])
    return not errs


ok = True
at = AppTest.from_file(APP, default_timeout=180)
ok &= run(at, "default (carbamazepine, pH 7, 25 C)")
for q in ["Oc1ccccc1", "NCC(=O)O", "glycine", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
          "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "C1CCOCC1", "[Na+].[O-]C(=O)c1ccccc1", "O=C(O)CCC(=O)O", "c1ccc2ccccc2c1",
          "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "ClC(Cl)=C(Cl)Cl", "C[Se]C", "OCC(O)CO"]:
    at.text_input(key="query").set_value(q)
    ok &= run(at, f"query {q[:30]}")
at.text_input(key="query").set_value("carbamazepine")
for ph, tc in [(0.0, 0), (14.0, 100), (3.0, 5), (10.0, 60)]:
    at.slider(key="pH").set_value(ph)
    at.slider(key="t_c").set_value(tc)
    ok &= run(at, f"pH {ph} T {tc}")
at.slider(key="pH").set_value(7.0)
at.slider(key="t_c").set_value(5)
next(w for w in at.number_input if w.label.startswith("measured k")).set_value(8.8e9)
next(w for w in at.checkbox if w.label == "use").check()
ok &= run(at, "anchored to a measured k (5 C)")
assert any("anchored to your measurement" in m.value for m in at.markdown), "anchored card missing"
at.text_input(key="query").set_value("OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
ok &= run(at, "PFOA (mechanism flags)")
assert any("perfluoroalkyl" in m.value for m in at.markdown), "perfluoro flag missing"
at.text_input(key="query").set_value("carbamazepine")
at.radio(key="oxidant").set_value("SO4")
ok &= run(at, "SO4")
at.text_input(key="query").set_value("NCC(=O)O")
ok &= run(at, "SO4 glycine")
at.radio(key="oxidant").set_value("OH")
ok &= run(at, "back to OH")
at.text_area[0].set_value("Oc1ccccc1\nCCO\nnot_a_smiles\nNCC(=O)O")
at.button[0].click()
ok &= run(at, "batch")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
