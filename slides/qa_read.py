# -*- coding: utf-8 -*-
import io
from pptx import Presentation
from pptx.util import Emu
pr = Presentation(r"wise-aes/slides/教育AI与Agent综述_具体版.pptx")
out = io.open(r"wise-aes/slides/qa_dump.txt", "w", encoding="utf-8")
out.write("slides: %d\n" % len(pr.slides))
for i, sl in enumerate(pr.slides, 1):
    out.write("\n===== Slide %d =====\n" % i)
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            t = sh.text_frame.text.replace("\n", " / ")
            out.write("  [%.1fx%.1f] %s\n" % (Emu(sh.width).inches, Emu(sh.height).inches, t))
        elif sh.has_chart:
            out.write("  [chart]\n")
        elif sh.has_table:
            for r in sh.table.rows:
                cells = [c.text for c in r.cells]
                mx = max((len(c) for c in cells), default=0)
                out.write("  [TBL maxchars=%d] %s\n" % (mx, " | ".join(cells)))
out.close()
print("ok")
