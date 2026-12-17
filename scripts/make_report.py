"""
Этап 5 (опциональный): генерация отчёта Word из report/ОТЧЕТ.md.

Основной механизм — **pypandoc** (обёртка над pandoc, ставится через pip):

    import pypandoc
    pypandoc.convert_file("input.md", "docx", outputfile="output.docx")

Рекомендуется `pypandoc-binary` — бинарник pandoc уже входит в wheel,
отдельная установка pandoc не нужна. Фолбэк — системный pandoc из PATH.

PDF не генерируется: при необходимости его можно получить из DOCX
одной командой (например, в LibreOffice:
    libreoffice --headless --convert-to pdf report/ОТЧЕТ.docx
или сохранить как PDF в Word).

Если ни pypandoc, ни pandoc не найдены — скрипт печатает инструкцию
и не прерывает пайплайн.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "ОТЧЕТ.md"
DOCX = ROOT / "report" / "ОТЧЕТ.docx"
DOCX_TEMPLATE = ROOT / "scripts" / "report-template.docx"


# ---------------------------------------------------------------------------
# Основной путь: pypandoc
# ---------------------------------------------------------------------------
def convert_with_pypandoc() -> bool:
    """True, если pypandoc доступен и DOCX создан."""
    try:
        import pypandoc
    except ImportError:
        return False

    extra = []
    if DOCX_TEMPLATE.exists():
        extra += ["--reference-doc", str(DOCX_TEMPLATE)]
    print("[REPORT] pypandoc -> DOCX")
    pypandoc.convert_file(
        str(SRC), "docx",
        outputfile=str(DOCX),
        extra_args=extra,
    )
    print(f"[REPORT] DOCX готов: {DOCX}")
    return True


# ---------------------------------------------------------------------------
# Фолбэк: системный pandoc из PATH
# ---------------------------------------------------------------------------
def convert_with_system_pandoc() -> bool:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        return False

    cmd = [pandoc, str(SRC), "-o", str(DOCX)]
    if DOCX_TEMPLATE.exists():
        cmd += ["--reference-doc", str(DOCX_TEMPLATE)]
    print("  $", " ".join(cmd))
    if subprocess.run(cmd, cwd=str(ROOT)).returncode != 0:
        print("[REPORT] ошибка генерации DOCX (системный pandoc)")
        return False
    print(f"[REPORT] DOCX готов: {DOCX}")
    return True


def main() -> int:
    if not SRC.exists():
        print(f"[REPORT] не найден {SRC}")
        return 1

    if convert_with_pypandoc() or convert_with_system_pandoc():
        print("[REPORT] PDF при необходимости: "
              "libreoffice --headless --convert-to pdf "
              "report/ОТЧЕТ.docx")
        return 0

    print("[REPORT] ни pypandoc, ни системный pandoc не найдены — "
          "пропускаю генерацию отчёта.")
    print("[REPORT] Вариант A (рекомендуется, только pip):")
    print("[REPORT]     pip install pypandoc-binary")
    print("[REPORT] Вариант B (системный пакет):")
    print("[REPORT]     sudo apt install pandoc")
    return 0  # не прерываем пайплайн


if __name__ == "__main__":
    sys.exit(main())
