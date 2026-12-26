"""Download selected open research assets, or verify an existing offline cache.

No network request without --download. Review the licenses in SOURCES.md first.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import subprocess
import tempfile
from urllib.parse import urlparse


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def inspect_entry(root,name,info):
    uri,size,expected=info
    u=urlparse(uri)
    if u.scheme!='https' or u.netloc not in {
        'vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com',
        'raw.githubusercontent.com','huggingface.co'}:
        raise ValueError('Unexpected research source')
    dest=Path(root)/name
    if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or '\\' in name \
            or root.resolve() not in dest.resolve().parents:
        raise ValueError('Unsafe local cache path')
    if not 0<size<=300_000_000 or len(expected)!=64 or any(c not in 'abcdef0123456789' for c in expected):
        raise ValueError('Unexpected asset size or checksum')
    return dest


def verify(p,info):
    if p.stat().st_size!=info[1] or digest(p)!=info[2]:
        raise ValueError(f'Checksum failed for {p}. Preserve it and choose a clean cache.')


def cached(root,name,info,download=False):
    dst=inspect_entry(Path(root),name,info)
    if dst.exists():
        verify(dst,info)
        return dst
    if not download:
        raise FileNotFoundError(f'Missing {name}. Pass --download after reading the data licenses.')
    url,size,_=info
    dst.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.incoming-',dir=dst.parent)
    os.close(fd)
    part=Path(tmp)
    try:
        # curl uses no account, client config, secret, token, or cookie jar.
        args=['curl','--disable','-fsSL','--proto','=https','--proto-redir','=https',
              '--max-redirs','4','--retry','1','--connect-timeout','20',
              '--max-time','360','--max-filesize',str(size),'-o',str(part),url]
        subprocess.run(args,check=True)
        verify(part,info)
        # Exclusive destination creation avoids replacing another user's output.
        os.link(part,dst)
    finally:
        part.unlink(missing_ok=True)
    return dst


def manifest():
    return json.loads(Path(__file__).with_name('files.json').read_text())


def main():
    m=manifest()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Dedicated data directory outside the source tree')
    p.add_argument('groups',nargs='+',choices=sorted(m))
    p.add_argument('--download',action='store_true',help='Fetch any missing files under the source terms')
    p.add_argument('--plan',action='store_true',help='Show size only')
    args=p.parse_args()
    transfers={key:info for group in dict.fromkeys(args.groups) for key,info in m[group].items()}
    print(f'{len(transfers)} files, {sum(x[1] for x in transfers.values()):,} bytes including cached content.')
    if args.plan:
        return
    for i,(name,meta) in enumerate(transfers.items(),1):
        cached(args.root,name,meta,args.download)
        print(f'{i}/{len(transfers)}  {name}',flush=True)


if __name__=='__main__':
    main()
