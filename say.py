import sys, time
from vieneu import Vieneu
text, out = sys.argv[1], sys.argv[2]
voice = sys.argv[3] if len(sys.argv) > 3 else "Thùy Dung"
t = Vieneu()
s = time.time()
a = t.infer(text, voice=voice)
t.save(a, out)
print("done", round(time.time() - s, 1), "s")
