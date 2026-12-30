import shutil, sys
p = r"C:\MLProject\explainability\code\analyze.py"
if len(sys.argv) > 1:
    p = sys.argv[1]
s = open(p, encoding="utf-8").read()
oldA = "    ds, cond, fam, seed = tag_parts(f); z = np.load(f, allow_pickle=True)\n"
newA = oldA + '    if fam == "flow":\n        continue\n'
oldB = "    F = pd.concat([pd.read_csv(f) for f in fa])\n"
newB = oldB + '    F = F[F["family"] != "flow"]\n'
assert s.count(oldA) == 1 and s.count(oldB) == 1, "lines not found exactly once; file not changed"
shutil.copy(p, p + ".bak")
open(p, "w", encoding="utf-8").write(s.replace(oldA, newA).replace(oldB, newB))
print("patched; backup at", p + ".bak")
