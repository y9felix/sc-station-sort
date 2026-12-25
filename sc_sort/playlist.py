import os
import subprocess
import tempfile
from pathlib import Path

from sc_sort.cluster import PlaylistPlan


def _atomic_write(target: Path, content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=".tmp",
        dir=target.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write(content)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_m3u8gen(m3u8gen_bin: Path, paths: list[Path]) -> str:
    payload = "\n".join(str(path) for path in paths) + "\n"
    result = subprocess.run(
        [str(m3u8gen_bin)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or "").strip() or f"exit status {result.returncode}"
        raise RuntimeError(f"m3u8gen failed: {detail}")
    return result.stdout


def write_playlists(
    plan: PlaylistPlan,
    out_dir: Path,
    m3u8gen_bin: Path,
    dry_run: bool = False,
    unsorted_name: str = "unsorted",
) -> dict[str, int]:
    safe_unsorted = Path(unsorted_name).name
    if not unsorted_name or unsorted_name in (".", "..") or safe_unsorted != unsorted_name:
        raise ValueError(f"invalid unsorted playlist name: {unsorted_name!r}")

    entries: list[tuple[str, list[Path]]] = []
    for name, paths in plan.playlists.items():
        safe_name = Path(name).name
        if not name or name in (".", "..") or safe_name != name:
            raise ValueError(f"invalid playlist name: {name!r}")
        unique_paths = sorted(dict.fromkeys(paths), key=str)
        if unique_paths:
            entries.append((name, unique_paths))

    if plan.unsorted:
        unsorted_paths = sorted(dict.fromkeys(plan.unsorted), key=str)
        if unsorted_paths:
            if unsorted_name in plan.playlists:
                raise ValueError(f"playlist name collides with unsorted name: {unsorted_name!r}")
            entries.append((unsorted_name, unsorted_paths))

    counts: dict[str, int] = {}
    if dry_run:
        for name, paths in entries:
            counts[name] = len(paths)
        return counts

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[str, str, int]] = []
    for name, paths in entries:
        content = _run_m3u8gen(m3u8gen_bin, paths)
        rendered.append((name, content, len(paths)))

    new_names = {f"{name}.m3u8" for name, _, _ in rendered}
    for name, content, count in rendered:
        _atomic_write(out_dir / f"{name}.m3u8", content)
        counts[name] = count

    for existing in out_dir.glob("*.m3u8"):
        if existing.name not in new_names and (
            existing.is_file() or existing.is_symlink()
        ):
            existing.unlink()

    return counts
