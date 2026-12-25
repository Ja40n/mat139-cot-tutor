from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"
FORBIDDEN_FRAGMENTS = (".venv/", "data/students/", ".git/", "__pycache__/", ".pytest_cache/")


def _build_variant_zip(version: str, lang: str, base_zip: Path) -> Path:
    out_zip = DIST_DIR / f"mat139-cot-tutor-v{version}-{lang}.zip"
    prefix = f"mat139-cot-tutor-v{version}-{lang}/"
    orig_prefix = f"mat139-cot-tutor-v{version}/"

    with zipfile.ZipFile(base_zip, "r") as zin, zipfile.ZipFile(
        out_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            name = info.filename
            if any(frag in name for frag in FORBIDDEN_FRAGMENTS):
                raise RuntimeError(f"Forbidden path detected in archive: {name}")
            if name.endswith("/.env") or name == ".env":
                raise RuntimeError(f"Secret .env file leaked into archive: {name}")

            rel = name[len(orig_prefix) :] if name.startswith(orig_prefix) else name
            new_name = prefix + rel
            if info.is_dir():
                zout.writestr(new_name, b"")
                continue

            data = zin.read(name)
            if rel == ".env.example":
                text = data.decode("utf-8")
                lines = []
                replaced = False
                for line in text.splitlines():
                    if line.strip().startswith("DEFAULT_LANG="):
                        lines.append(f"DEFAULT_LANG={lang}")
                        replaced = True
                    else:
                        lines.append(line)
                if not replaced:
                    lines.insert(0, f"DEFAULT_LANG={lang}")
                data = ("\n".join(lines) + "\n").encode("utf-8")
            zout.writestr(new_name, data)

    # Verify the produced ZIP cleanly
    with zipfile.ZipFile(out_zip, "r") as zchk:
        names = zchk.namelist()
        assert any(n.endswith("/.env.example") for n in names), f"Missing .env.example in {out_zip}"
        env_text = zchk.read(f"{prefix}.env.example").decode("utf-8")
        assert f"DEFAULT_LANG={lang}" in env_text, f"Expected DEFAULT_LANG={lang} in {out_zip}"
        assert f"{prefix}README.md" in names
        assert f"{prefix}README.zh-CN.md" in names
        assert f"{prefix}docs/mat139-reviewer-cheat-sheet.en.md" in names
        assert f"{prefix}docs/mat139-reviewer-cheat-sheet.md" in names
        for n in names:
            assert not any(frag in n for frag in FORBIDDEN_FRAGMENTS), f"Leaked path {n}"
            assert not n.endswith("/.env"), f"Leaked .env in {n}"
    return out_zip


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "0.4.0"
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    base_zip = DIST_DIR / f"_base_v{version}.zip"

    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--prefix=mat139-cot-tutor-v{version}/",
            "-o",
            str(base_zip),
            "HEAD",
        ],
        cwd=ROOT,
        check=True,
    )

    en_zip = _build_variant_zip(version, "en", base_zip)
    zh_zip = _build_variant_zip(version, "zh", base_zip)
    base_zip.unlink(missing_ok=True)

    nb_src = ROOT / "colab" / "train_and_generate.ipynb"
    nb_dst = DIST_DIR / f"train_and_generate_v{version}.ipynb"
    shutil.copy2(nb_src, nb_dst)

    print(f"Built EN package : {en_zip} ({en_zip.stat().st_size:,} bytes)")
    print(f"Built ZH package : {zh_zip} ({zh_zip.stat().st_size:,} bytes)")
    print(f"Copied Colab NB  : {nb_dst} ({nb_dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
