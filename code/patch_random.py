import shutil, sys
p = r"C:\MLProject\explainability\code\retrain_faith.py"
if len(sys.argv) > 1:
    p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old1 = 'choices=["shap", "ig", "random"])'
new1 = 'choices=["shap", "ig", "random", "random2", "random3", "random4", "random5"])'
old2 = '                    rank["random"] = np.random.default_rng(1000 * seed + k).permutation(t.d)\n'
new2 = old2 + ('                    for j in (2, 3, 4, 5):\n'
               '                        rank[f"random{j}"] = np.random.default_rng(1000 * seed + k + 100000 * j).permutation(t.d)\n')
assert s.count(old1) == 1 and s.count(old2) == 1, "pattern not found exactly once; file not changed"
shutil.copy(p, p + ".bak")
open(p, "w", encoding="utf-8").write(s.replace(old1, new1).replace(old2, new2))
print("patched; backup at", p + ".bak")
