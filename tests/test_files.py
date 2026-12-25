"""Reading files safely: types, encodings, limits, isolation, passages and folder rules."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assistant.files import extract as extract_module
from assistant.files.chunk import MAX_CHUNK_CHARS, MAX_WORDS, chunk_sections
from assistant.files.extract import ExtractError, Section, decode, extract
from assistant.files.paths import (
    LINK_NOT_FOLLOWED,
    ONLINE_ONLY,
    THROUGH_LINK,
    FolderError,
    check_folder,
    inside,
    walk,
)
from assistant.files.worker import IsolatedReader, extract_isolated
from assistant.winjob import KillOnCloseJob
from evals.docgen import make_docx, make_pdf


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8", newline="\n")
    else:
        path.write_bytes(data)
    return path


def test_plain_text_encodings(tmp_path: Path) -> None:
    assert decode(b"Mira's beans") == "Mira's beans"
    assert decode("café".encode("cp1252")) == "café"
    assert decode("\ufeffnamaste".encode("utf-16")).lstrip("\ufeff") == "namaste"
    assert decode(b"\xef\xbb\xbfhello") == "hello"
    with pytest.raises(ExtractError, match="binary"):
        decode(b"MZ\x00\x00\x01")
    sections, warnings = extract(write(tmp_path / "a.txt", "Beans by the north fence."))
    assert sections == [Section("Beans by the north fence.")] and warnings == []


def test_markdown_sections_follow_headings_but_not_code(tmp_path: Path) -> None:
    text = "Intro line.\n\n# Garden\nBeans here.\n\n```\n# not a heading\n```\n## Shed\nTrays.\n"
    sections, _ = extract(write(tmp_path / "n.md", text))
    assert [s.heading for s in sections] == [None, "Garden", "Garden / Shed"]
    assert "# not a heading" in sections[1].text


def test_a_heading_carries_the_headings_above_it(tmp_path: Path) -> None:
    """Three journals' "Harvest" passages looked the same, so the model added up three weeks' leeks
    when asked about one week (round 4, row 4.18). Each passage now names the headings it sits under."""
    text = (
        "# Plot 7 journal: 2 March 2026\n## Harvest\nLeeks.\n### Notes\nDry.\n"
        "## Weather\nRain.\n# Index\nAll.\n"
    )
    sections, _ = extract(write(tmp_path / "j.md", text))
    assert [s.heading for s in sections] == [
        "Plot 7 journal: 2 March 2026",
        "Plot 7 journal: 2 March 2026 / Harvest",
        "Plot 7 journal: 2 March 2026 / Harvest / Notes",
        "Plot 7 journal: 2 March 2026 / Weather",
        "Index",
    ]
    page = (
        "<body><h1>Journal: 8 June</h1><p>Intro.</p><h2>Harvest</h2><p>Leeks.</p>"
        "<h2>Weather</h2><p>Sun.</p></body>"
    )
    sections, _ = extract(write(tmp_path / "j.html", page))
    assert [s.heading for s in sections] == [
        "Journal: 8 June",
        "Journal: 8 June / Harvest",
        "Journal: 8 June / Weather",
    ]
    doc = make_docx(
        [
            ("Title", "Journal"),
            (None, "Intro."),
            ("Heading2", "Harvest"),
            (None, "Leeks."),
            ("Heading1", "Shed"),
            (None, "Trays."),
        ]
    )
    sections, _ = extract(write(tmp_path / "j.docx", doc))
    assert [s.heading for s in sections] == ["Journal", "Journal / Harvest", "Journal / Shed"]


def test_html_drops_scripts_and_keeps_headings(tmp_path: Path) -> None:
    page = (
        "<html><head><title>x</title><script>alert(1)</script></head>"
        "<body><h2>Compost</h2><p>Add card.</p></body></html>"
    )
    sections, _ = extract(write(tmp_path / "p.html", page))
    assert len(sections) == 1 and sections[0].heading == "Compost"
    assert "Add card." in sections[0].text and "alert" not in sections[0].text


def test_docx_headings_and_dtd_refused(tmp_path: Path) -> None:
    doc = make_docx(
        [("Heading1", "Garden"), (None, "Beans by the fence."), ("Heading1", "Shed"), (None, "Trays.")]
    )
    sections, _ = extract(write(tmp_path / "d.docx", doc))
    assert [(s.heading, s.text.splitlines()[-1]) for s in sections] == [
        ("Garden", "Beans by the fence."),
        ("Shed", "Trays."),
    ]
    bomb = '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>'
    with pytest.raises(ExtractError, match="safely"):
        extract(write(tmp_path / "bomb.docx", make_docx([(None, "&lol2;")], doctype=bomb)))
    with pytest.raises(ExtractError, match="valid"):
        extract(write(tmp_path / "fake.docx", b"not a zip"))


def test_pdf_pages_are_numbered(tmp_path: Path) -> None:
    pdf = make_pdf(["Seed order: runner beans and chard.", "Page two (the shed): four trays."])
    sections, _ = extract(write(tmp_path / "s.pdf", pdf))
    assert [s.page for s in sections] == [1, 2]
    assert "runner beans" in sections[0].text and "four trays" in sections[1].text
    with pytest.raises(ExtractError):
        extract(write(tmp_path / "broken.pdf", b"%PDF-1.4 garbage"))


def test_limits_and_unsupported_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ExtractError, match="not read"):
        extract(write(tmp_path / "x.exe", b"MZ"))
    sections, warnings = extract(write(tmp_path / "long.txt", "word " * 100), max_chars=50)
    assert sum(len(s.text) for s in sections) == 50 and warnings
    monkeypatch.setattr(extract_module, "MAX_FILE_BYTES", 10)
    with pytest.raises(ExtractError, match="larger"):
        extract(write(tmp_path / "big.txt", "x" * 11))


def test_isolated_reader_returns_sections_errors_and_timeouts(tmp_path: Path) -> None:
    ok = extract_isolated(write(tmp_path / "a.md", "# Garden\nBeans."))
    assert ok.error is None and ok.sections == [Section("# Garden\nBeans.", None, "Garden")]
    bad = extract_isolated(write(tmp_path / "b.docx", b"not a zip"))
    assert bad.error == "not a valid .docx file" and bad.sections == []
    slow = extract_isolated(tmp_path / "a.md", timeout_s=0.001)
    assert slow.error is not None and "longer than" in slow.error


def test_one_reader_serves_many_files_and_recovers(tmp_path: Path) -> None:
    good = [write(tmp_path / f"n{i}.md", f"# Note {i}\nBeans {i}.") for i in range(5)]
    with IsolatedReader(timeout_s=20, recycle_after=3) as reader:
        assert [reader.read(p).sections[0].heading for p in good] == [f"Note {i}" for i in range(5)]
        assert reader.read(write(tmp_path / "bad.docx", b"PK broken")).error == "not a valid .docx file"
        first = reader._proc
        assert first is not None
        first.kill()  # a crash between files: the next read starts a fresh worker
        first.wait()
        assert reader.read(good[0]).error is None and reader._proc is not first
        reader.timeout_s = 0.001
        big = write(tmp_path / "big.txt", "Runner beans climb canes. " * 200_000)  # 5 MB: well over 1 ms
        assert "longer than" in (reader.read(big).error or "")
        reader.timeout_s = 20
        assert reader.read(good[2]).sections[0].heading == "Note 2"
    assert reader._proc is None


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows-only")
def test_memory_cap_stops_a_greedy_process() -> None:
    job = KillOnCloseJob(memory_limit_bytes=200 * 1024 * 1024)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.5); x = bytearray(600 * 1024 * 1024)"]
    )
    job.assign(proc)
    assert proc.wait(timeout=60) != 0
    job.close()


def test_reader_without_its_limits_reads_nothing_and_leaves_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[subprocess.Popen[bytes]] = []

    def refuse(_job: KillOnCloseJob, proc: subprocess.Popen[bytes]) -> None:
        started.append(proc)
        raise OSError("assign refused")

    monkeypatch.setattr(KillOnCloseJob, "assign", refuse)
    note = tmp_path / "note.txt"
    note.write_text("Beans need canes.", encoding="utf-8")
    with IsolatedReader() as reader:
        result = reader.read(note)
    assert result.error is not None and "memory limit" in result.error
    assert started and all(p.poll() is not None for p in started)


def test_passages_are_exact_slices_within_size(tmp_path: Path) -> None:
    text = " ".join(f"Sentence number {i} is about beans and canes." for i in range(300))
    sections = [Section(text, 3, "Garden")]
    chunks = chunk_sections(sections)
    assert len(chunks) > 3
    for c in chunks:
        assert sections[c.section].text[c.start : c.end] == c.text
        assert len(c.text.split()) <= MAX_WORDS and c.page == 3 and c.heading == "Garden"
    assert chunks[0].start == 0 and chunks[-1].end == len(text)


def test_a_long_unbroken_string_is_cut_into_passages_of_bounded_size() -> None:
    """One 'word' of 100,000 characters (a pasted key, a base64 blob) became one passage, far past what
    the embedding model takes (round 3 review L7)."""
    text = "Intro sentence. " + "Q" * 100_000 + " Outro sentence."
    chunks = chunk_sections([Section(text)])
    assert max(len(c.text) for c in chunks) <= MAX_CHUNK_CHARS
    assert "".join(c.text for c in chunks).replace(" ", "") == text.replace(" ", "")


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.text(
            alphabet=st.characters(categories=["L", "N", "Zs"], include_characters=".!?\n"), max_size=3000
        ),
        min_size=1,
        max_size=4,
    )
)
def test_passages_cover_every_word(texts: list[str]) -> None:
    sections = [Section(t) for t in texts]
    chunks = chunk_sections(sections)
    for index, section in enumerate(sections):
        covered = [False] * len(section.text)
        for c in chunks:
            if c.section == index:
                assert section.text[c.start : c.end] == c.text
                for k in range(c.start, c.end):
                    covered[k] = True
        assert all(covered[k] or section.text[k].isspace() for k in range(len(section.text)))


def test_folder_rules(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    notes = tmp_path / "notes"
    notes.mkdir()
    assert check_folder(f'"{notes}"', app_root) == notes.resolve()
    refused = [
        ("", "full path"),
        ("notes", "full path"),
        (str(tmp_path / "missing"), "does not exist"),
        (str(app_root), "own folder"),
        (Path(tmp_path).anchor, "whole drive"),
    ]
    for raw, reason in refused:
        with pytest.raises(FolderError, match=reason):
            check_folder(raw, app_root)
    with pytest.raises(FolderError, match="file"):
        check_folder(str(write(tmp_path / "f.txt", "x")), app_root)


@pytest.mark.parametrize(
    "raw",
    [r"\\?\{root}", r"\\.\{root}", r"\\host\share\notes", "//host/share/notes", r"\\?\UNC\host\share\notes"],
)
def test_only_folders_on_this_computers_own_drives_can_be_added(tmp_path: Path, raw: str) -> None:
    """A device-path prefix ("//?/") kept the path from matching the app's own and system folders,
    and a network share would be read over the network, where the socket guard cannot see (round 3
    review M4)."""
    app_root = tmp_path / "app"
    (app_root / "personal").mkdir(parents=True)
    # On Linux the backslash forms are relative paths, refused for that reason instead
    reason = "this computer's own drives" if sys.platform == "win32" or raw.startswith("//") else ""
    with pytest.raises(FolderError, match=reason):
        check_folder(raw.format(root=app_root / "personal"), app_root)


def test_a_network_path_is_refused_before_anything_resolves_it(
    tmp_path: Path, network_resolves: list[str]
) -> None:
    """The read_file tool passed the model's path to resolve() before checking that it lay inside an
    added folder, so a planted line could make Windows contact any host (round 4 review, finding 1)."""
    folder = tmp_path / "notes"
    write(folder / "beans.md", "Beans.")
    folder = Path(os.path.realpath(folder))
    for raw in (r"\\host\share\beans.md", "//host/share/beans.md", str(folder / ".." / "beans.md")):
        assert inside(folder, Path(raw)) is None, raw
    assert network_resolves == []
    assert inside(folder, folder / "beans.md") == folder / "beans.md"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
def test_walk_skips_links_out_of_the_folder(tmp_path: Path) -> None:
    import _winapi

    outside = tmp_path / "outside"
    write(outside / "secret.txt", "not yours")
    folder = tmp_path / "notes"
    write(folder / "beans.md", "Beans.")
    write(folder / "sub" / "shed.txt", "Trays.")
    write(folder / ".hidden" / "x.txt", "hidden")
    write(folder / "tool.exe", b"MZ")
    _winapi.CreateJunction(str(outside), str(folder / "escape"))
    found = {p.relative_to(folder).as_posix(): reason for p, reason in walk(folder.resolve())}
    assert found == {
        "beans.md": None, "escape": LINK_NOT_FOLLOWED, "sub/shed.txt": None, "tool.exe": "type not read"
    }  # fmt: skip
    assert inside(folder.resolve(), folder / "escape" / "secret.txt") is None


def _follows(monkeypatch: pytest.MonkeyPatch, links: list[Path]) -> list[str]:
    """Paths through one of `links` that something resolved or stat()ed, which follows the link."""
    followed: list[str] = []
    real_resolve, real_stat = Path.resolve, Path.stat

    def through(path: Path) -> bool:
        return any(path == link or link in path.parents for link in links)

    def resolve(self: Path, strict: bool = False) -> Path:
        if through(self):
            followed.append(str(self))
        return real_resolve(self, strict=strict)

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if follow_symlinks and through(self):
            followed.append(str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "stat", stat)
    return followed


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
def test_a_path_through_a_junction_is_refused_before_it_is_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """inside() resolved the path, which follows every link on the way, and only then checked where it
    ended (round 5, row 5.1)."""
    import _winapi

    outside = tmp_path / "outside"
    write(outside / "secret.txt", "not yours")
    folder = (tmp_path / "notes").resolve()
    write(folder / "beans.md", "Beans.")
    _winapi.CreateJunction(str(outside), str(folder / "escape"))
    followed = _follows(monkeypatch, [folder / "escape"])
    assert inside(folder, folder / "escape" / "secret.txt") is None
    assert inside(folder, folder / "beans.md") == folder / "beans.md"
    assert followed == []


def test_links_in_a_folder_are_listed_but_never_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link inside an added folder was resolved and stat()ed on every scan. Its target can be a network
    path (//host/share), and following it makes Windows contact that host with the person's sign-in,
    where the socket guard cannot see (round 5, row 5.1). The targets here are local."""
    outside = tmp_path / "outside"
    write(outside / "secret.md", "not yours")
    write(outside / "dir" / "inner.md", "not yours either")
    folder = (tmp_path / "notes").resolve()
    write(folder / "beans.md", "Beans.")
    try:
        (folder / "notes.md").symlink_to(outside / "secret.md")
        (folder / "more").symlink_to(outside / "dir", target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot make symbolic links (Windows needs Developer Mode)")
    links = [folder / "notes.md", folder / "more"]
    followed = _follows(monkeypatch, links)
    found = {p.relative_to(folder).as_posix(): reason for p, reason in walk(folder)}
    assert found == {"beans.md": None, "more": LINK_NOT_FOLLOWED, "notes.md": LINK_NOT_FOLLOWED}
    assert inside(folder, folder / "notes.md") is None
    assert inside(folder, folder / "more" / "inner.md") is None
    assert followed == []


def test_online_only_files_and_folders_are_listed_but_never_read(tmp_path: Path) -> None:
    """A OneDrive file that lives only in the cloud is a placeholder: opening or reading it makes the sync
    client download it, a connection the socket guard cannot see, and gigabytes on the drive. Scans read
    every one (round 6, row 6.2). Windows marks them with attributes; this test sets the one a user can."""
    if sys.platform != "win32":
        pytest.skip("file attributes are Windows only")
    import ctypes

    folder = (tmp_path / "notes").resolve()
    write(folder / "here.md", "# Here\n\nOn this disk.")
    cloud = write(folder / "cloud.md", "# Cloud\n\nOnly a placeholder in real life.")
    synced = folder / "synced"
    write(synced / "inner.md", "Inside an online-only folder.")
    kernel = ctypes.windll.kernel32
    for path in (cloud, synced):
        assert kernel.SetFileAttributesW(str(path), kernel.GetFileAttributesW(str(path)) | 0x1000)  # OFFLINE
    found = {p.relative_to(folder).as_posix(): reason for p, reason in walk(folder)}
    assert found == {"cloud.md": ONLINE_ONLY, "here.md": None, "synced": ONLINE_ONLY}
    assert inside(folder, cloud) is None and inside(folder, synced / "inner.md") is None  # read_file too
    assert inside(folder, folder / "here.md") == folder / "here.md"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
def test_a_folder_typed_through_a_link_is_refused_before_it_is_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding a folder resolved the typed path, which follows any link on the way: a symbolic link can lead
    to a network path, and following it contacts that host (round 6, row 6.5)."""
    import _winapi

    real = tmp_path / "real"
    write(real / "notes" / "beans.md", "Beans.")
    _winapi.CreateJunction(str(real), str(tmp_path / "via"))
    followed = _follows(monkeypatch, [tmp_path / "via"])
    with pytest.raises(FolderError, match="goes through a link"):
        check_folder(str(tmp_path / "via" / "notes"), tmp_path / "app")
    assert followed == []
    assert THROUGH_LINK.startswith("That path goes through a link")
    assert check_folder(str(real / "notes"), tmp_path / "app") == (real / "notes").resolve()
