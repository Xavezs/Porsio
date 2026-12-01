"""Galeri audit lokal; tidak mengunggah gambar ke layanan lain."""
import html
from pathlib import Path
from .common import read_csv


def create_gallery(data_root):
    audit = Path(data_root) / "audit"
    pairs = read_csv(audit / "near_pairs.csv")
    quarantine = read_csv(audit / "quarantine.csv")
    esc = html.escape
    sections = ['<!doctype html><html lang="id"><meta charset="utf-8"><title>Audit gambar makanan</title>',
                '<style>body{font:16px system-ui;max-width:1000px;margin:35px auto;padding:16px}article{border-bottom:1px solid #ccc;padding:16px 0}img{width:220px;height:160px;object-fit:contain;background:#eee}code{overflow-wrap:anywhere}summary{cursor:pointer}figure{display:inline-block;margin:8px}figcaption{max-width:220px}</style>',
                '<h1>Audit gambar makanan</h1><p>dHash menghasilkan kandidat kemiripan, bukan bukti bahwa gambar sama. Kandidat dikelompokkan secara konservatif. Tinjau label sebelum pembagian final dibekukan.</p>',
                '<h2>Karantina konflik label</h2>']
    for row in quarantine:
        sections.append(f'<article><img loading="lazy" src="../{esc(row["path"])}"><p>{esc(row["labels"])}</p><code>{esc(row["path"])}</code></article>')
    sections.append(f'<h2>{len(pairs)} pasangan kandidat serupa</h2>')
    for i, row in enumerate(pairs, 1):
        sections.append(f'<details><summary>Pasangan {i} — jarak {row["distance"]} — {esc(row["label_a"])} / {esc(row["label_b"])}</summary><article>')
        for suffix in ["a", "b"]:
            sections.append(f'<figure><img loading="lazy" src="../{esc(row["path_" + suffix])}"><figcaption>{esc(row["label_" + suffix])}<br><code>{esc(row["path_" + suffix])}</code></figcaption></figure>')
        sections.append('</article></details>')
    sections.append('</html>')
    (audit / "gallery.html").write_text("".join(sections), encoding="utf-8")
