"""Generate the RudriQ design-partner one-pager (PDF).

The one-page overview for engineers piloting RudriQ in a RAG application.

Visual identity reuses the same accent and Latin-1 sanitization as
``rudriq.export.pdf`` so the brief and the audit report look like
they come from the same tool — they do.

Run:

    python assets/onepager.py             # writes ./rudriq_onepager.pdf
    python assets/onepager.py path.pdf    # writes to a specific path
"""

from __future__ import annotations

import sys
from pathlib import Path

from fpdf import FPDF

# Match rudriq.export.pdf for visual consistency.
ACCENT = (11, 79, 108)       # 0B4F6C
DARK = (26, 26, 26)
GRAY = (102, 102, 102)
RULE = (220, 220, 220)


# The exporter sanitizes Unicode to Latin-1 because fpdf2's built-in
# Helvetica is core, not TTF. Keep the substitution table aligned with
# rudriq.export.pdf so the two outputs handle the same character set.
_UNICODE_TO_ASCII = {
    "—": "-",
    "–": "-",
    "−": "-",
    "…": "...",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    " ": " ",
    "→": "->",
    "•": "-",
}


def _safe(text: str) -> str:
    for src, dst in _UNICODE_TO_ASCII.items():
        if src in text:
            text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class _OnePager(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="Letter")
        # Single-page document — no auto-break. The layout is sized to
        # fit; if a future edit overflows we want a hard failure rather
        # than a silent overflow onto page 2.
        self.set_auto_page_break(auto=False, margin=10)
        self.set_margins(15, 14, 15)
        # Determinism (matches rudriq.export.pdf): no wall-clock in
        # metadata so two builds produce byte-identical PDFs.
        from datetime import datetime, timezone
        self.set_creation_date(datetime(2026, 5, 25, tzinfo=timezone.utc))
        self.set_producer(_safe("RudriQ one-pager generator"))
        self.set_title(_safe("RudriQ - Design partner brief"))
        self.set_subject(_safe("RAG debugging and retrieval regression checks"))

    def cell(self, *args, **kwargs):
        if len(args) >= 3:
            args = (args[0], args[1], _safe(args[2]), *args[3:])
        elif "text" in kwargs:
            kwargs["text"] = _safe(kwargs["text"])
        return super().cell(*args, **kwargs)

    def multi_cell(self, *args, **kwargs):
        if len(args) >= 3:
            args = (args[0], args[1], _safe(args[2]), *args[3:])
        elif "text" in kwargs:
            kwargs["text"] = _safe(kwargs["text"])
        return super().multi_cell(*args, **kwargs)

    # -- typography ------------------------------------------------
    def title_block(self) -> None:
        self.set_xy(self.l_margin, self.t_margin)
        self.set_font("Helvetica", "B", 26)
        self.set_text_color(*ACCENT)
        self.cell(0, 10, "RudriQ", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 10.5)
        self.set_text_color(*DARK)
        self.multi_cell(
            0, 4.8,
            "RudriQ is a local Python tool for debugging retrieval. "
            "See which source reached a prompt, compare against a known-good "
            "run, and turn the fix into a CI check.",
            new_x="LMARGIN", new_y="NEXT",
        )
        # Accent rule.
        y = self.get_y() + 1.5
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.6)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.set_y(y + 2.5)

    def section(self, heading: str, body_lines: list[str]) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*ACCENT)
        self.cell(0, 5, heading.upper(), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(*DARK)
        self.set_font("Helvetica", "", 9.5)
        for line in body_lines:
            if line.startswith("- "):
                self.set_x(self.l_margin + 4)
                self.cell(3, 4.6, "-")
                self.multi_cell(
                    self.w - self.r_margin - self.l_margin - 4 - 3,
                    4.6, line[2:],
                    new_x="LMARGIN", new_y="NEXT",
                )
            else:
                self.set_x(self.l_margin)
                self.multi_cell(
                    0, 4.6, line,
                    new_x="LMARGIN", new_y="NEXT",
                )
        self.ln(2)

    def footer_block(self) -> None:
        # Pinned to ~25mm from the bottom so the layout is stable.
        self.set_y(self.h - 25)
        self.set_draw_color(*RULE)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*ACCENT)
        self.cell(0, 5, "THE ASK", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*DARK)
        self.multi_cell(
            0, 4.6,
            "We're looking for a LangChain team to try RudriQ on one "
            "retrieval regression and see whether the resulting CI check "
            "is useful enough to keep. Start with the offline demo in the README.",
            new_x="LMARGIN", new_y="NEXT",
        )
        self.ln(1)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*GRAY)
        self.cell(
            0, 4,
            "Kishan Raj VG  -  github.com/kishanraj41/rudriq",
        )


def build_pdf(output_path: str | Path = "rudriq_onepager.pdf") -> str:
    pdf = _OnePager()
    pdf.add_page()
    pdf.title_block()

    pdf.section(
        "The problem",
        [
            "A reranker changes or a filter disappears. The model still "
            "answers, but it quotes a stale policy. A retrieval result list "
            "alone doesn't tell you what the model saw.",
        ],
    )

    pdf.section(
        "What RudriQ does",
        [
            "- Compare retrieval and prompt-source links from a broken "
            "run with a known-good baseline.",
            "- Check required and forbidden source IDs on fresh recordings "
            "in CI and flag incomplete evidence.",
            "- Share a metadata-only .rq recording and inspect it offline "
            "without rerunning the application or model.",
        ],
    )

    pdf.section(
        "What the check sees",
        [
            "For LangChain, pass the final model-input text. RudriQ compares "
            "it with chunks seen by its retriever callbacks and keeps the text "
            "out of the recording. It cannot verify rewritten or unobserved "
            "chunks. Source checks don't judge answer quality.",
        ],
    )

    pdf.section(
        "Try it",
        [
            "The offline LangChain policy example switches from a 30-day "
            "return window to 14 days when the archive filter disappears. "
            "The diff shows the source change, and the check rejects the "
            "archived policy. The answer uses a stub, not a live model.",
        ],
    )

    pdf.footer_block()
    out = str(output_path)
    pdf.output(out)
    return out


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "rudriq_onepager.pdf"
    path = build_pdf(out)
    print(f"One-pager written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
