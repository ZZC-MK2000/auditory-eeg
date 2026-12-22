"""Fetch recordings from the public ZIP by cohort with integrity checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import struct
import subprocess
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1] / "tmp/ci_transfer"
URL = "https://zenodo.org/records/17639963/files/data%20set.zip?download=1"
SIZE = 70837623237
CHUNK = 16 * 1024**2

def fetch(start, end, path):
    # Retain partial bytes across resets. Only append if the server returned
    # the exact requested range of this fixed archive.
    expected=end-start+1
    for attempt in range(20):
        have=path.stat().st_size if path.exists() else 0
        if have==expected:
            return
        if have>expected:
            raise ValueError(f"Unexpected partial size: {path}")
        first=start+have
        segment=path.with_suffix(path.suffix+".incoming")
        header=path.with_suffix(path.suffix+".headers")
        cmd=["curl.exe","-fsSL","--connect-timeout","20","--max-time","180",
             "--range",f"{first}-{end}","--max-filesize",str(end-first+1),
             "-D",str(header),URL,"-o",str(segment)]
        if os.environ.get("CI_ZENODO_ROUTE"):
            cmd[1:1]=["--proxy",os.environ["CI_ZENODO_ROUTE"]]
        if segment.exists():
            segment.unlink()
        subprocess.run(cmd)
        content_range=f"content-range: bytes {first}-{end}/{SIZE}"
        valid=header.exists() and content_range in header.read_text(errors="replace").lower().splitlines()
        if valid and segment.exists() and 0<segment.stat().st_size<=end-first+1:
            with path.open("ab") as output,segment.open("rb") as source:
                shutil.copyfileobj(source,output)
            segment.unlink()
            header.unlink()
            if path.stat().st_size==expected:
                return
        time.sleep(min(60,5*(attempt+1)))
    raise RuntimeError(f"Range request failed at {start}:{end}")

def directory_entries(data):
    i = data.index(b"PK\x01\x02")
    entries = []
    while data[i:i+4] == b"PK\x01\x02":
        n, x, c = struct.unpack_from("<HHH", data, i+28)
        entry = zipfile.ZipInfo(data[i+46:i+46+n].decode())
        entry.compress_type = struct.unpack_from("<H", data, i+10)[0]
        entry.CRC, entry.compress_size, entry.file_size = struct.unpack_from("<III",data,i+16)
        entry.header_offset = struct.unpack_from("<I",data,i+42)[0]
        entry.extra = data[i+46+n:i+46+n+x]
        if entry.header_offset == 0xffffffff:
            assert entry.extra[:2] == bytes((1,0))
            entry.header_offset = struct.unpack_from("<Q",entry.extra,4)[0]
        entries.append(entry)
        i += 46+n+x+c
    assert len(entries)==833
    return entries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("CI", "NH"), default="CI")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    tail = ROOT/"directory.bin"
    if not tail.exists():
        fetch(SIZE-1048576,SIZE-1,tail)
    infos = directory_entries(tail.read_bytes())
    members = [i for i in infos if i.filename.startswith(f"data set/{args.cohort}") and not i.is_dir()]
    seen = set()
    tasks = []
    for i in members:
        target = ROOT/i.filename
        if i.filename.endswith(".wav"):
            if i.CRC in seen:
                continue
            seen.add(i.CRC)
            target = ROOT/"audio"/Path(i.filename).name
        if target.exists():
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        start = i.header_offset
        # read header and enough extra bytes for the ZIP64 local header
        count = 30 + len(i.filename.encode()) + 128 + i.compress_size
        tasks.append((i,target,start,count))
    tasks.sort(key=lambda job: (job[0].filename.endswith(".edf"),job[0].filename))
    print("Members to fetch",len(tasks),flush=True)
    def process(job):
        i,target,start,count=job
        parts=[]
        for shift in range(0,count,CHUNK):
            n=min(CHUNK,count-shift)
            path=target.with_suffix(f".part{shift}")
            if not path.exists() or path.stat().st_size!=n:
                fetch(start+shift,start+shift+n-1,path)
            parts.append(path)
        temp=target.with_suffix(".building")
        dec=zlib.decompressobj(-15)
        remaining=i.compress_size
        crc=0
        with temp.open("wb") as out:
            for j,path in enumerate(parts):
                buf=path.read_bytes()
                if j==0:
                    assert buf[:4]==b"PK\x03\x04"
                    n,x=struct.unpack_from("<HH",buf,26)
                    assert buf[30:30+n].decode()==i.filename
                    buf=buf[30+n+x:]
                buf=buf[:remaining]
                remaining-=len(buf)
                data=dec.decompress(buf) if i.compress_type==8 else buf
                crc=zlib.crc32(data,crc)
                out.write(data)
        assert not remaining and crc==i.CRC and temp.stat().st_size==i.file_size
        temp.replace(target)
        for path in parts:
            path.unlink()
        print(target.relative_to(ROOT),flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(process,tasks))

if __name__=="__main__":
    main()
