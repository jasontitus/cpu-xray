"""Fixed-work Python-Markdown benchmark: render a synthetic document N times."""
import sys
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else ".")
import markdown

def document():
    parts = []
    for i in range(400):
        parts.append(f"## Section {i}\n\nSome *emphasis*, **strong text**, `inline code` and a [link](http://example.com/{i}).\n"
                     f"A second line with an auto link <http://example.org/{i}> & entity &amp; text.\n\n"
                     f"- item one {i}\n- item two with _underscores_\n  - nested **item**\n\n"
                     f"> quoted text {i}\n> continues here\n\n"
                     f"    code block line {i}\n    another line\n\n"
                     f"1. first\n2. second\n\n| a | b |\n|---|---|\n| {i} | x |\n\n")
    return "".join(parts)

text = document()
iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 5
extensions = ["markdown.extensions.tables", "markdown.extensions.fenced_code"] if (len(sys.argv) > 2 and sys.argv[2] == "ext") else []
total = 0
for _ in range(iterations):
    total += len(markdown.markdown(text, extensions=extensions))
print(total)
