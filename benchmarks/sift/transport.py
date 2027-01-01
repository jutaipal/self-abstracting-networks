"""One bounded network operation per disposable child. No shell, redirects or retries."""
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

NOAA='https://www.ncei.noaa.gov/pub/data/ghcn/daily/'
CROSS='https://api.crossref.org/works?'
LIMIT=105*1024*1024


def allowed(url):
    return bool(url.startswith(CROSS) or re.fullmatch(
        r'https://raw\.githubusercontent\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[0-9a-f]{40}/[A-Za-z0-9_./-]+',url)
        or url==NOAA+'ghcnd-stations.txt' or
        re.fullmatch(re.escape(NOAA)+r'all/[A-Z0-9]{11}\.dly',url)) and '..' not in url


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def receive(url,limit):
    if not allowed(url) or not 0<limit<=LIMIT:
        raise ValueError('unapproved source or size')
    req=urllib.request.Request(url,headers={'User-Agent':
        'SIFT-Research/0.2 (https://github.com/jutaipal/self-abstracting-networks)'})
    with urllib.request.build_opener(Direct).open(req,timeout=7) as r:
        size=r.getheader('Content-Length')
        if r.status!=200 or size and int(size)>limit:
            raise ValueError('bad status or length')
        body=r.read(limit+1)
        if not body or len(body)>limit or size and len(body)!=int(size):
            raise ValueError('empty, oversized or truncated response')
        return body


def isolated(script,seconds,payload):
    """A socket inactivity timeout alone cannot bound DNS or a drip feed."""
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','SSL_CERT_FILE','SSL_CERT_DIR') if k in os.environ}
    try:
        done=subprocess.run([sys.executable,'-I',str(script)],input=payload,env=env,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=seconds,check=False)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError('request wall deadline') from exc
    if done.returncode:
        msg=done.stderr.decode(errors='replace').strip()
        raise OSError(msg if re.fullmatch(r'(HTTP [0-9]{3}|[a-zA-Z]+Error|[a-zA-Z]+Exception)',msg)
                      else 'request failed')
    return done.stdout


def fetch(url,limit,seconds):
    if not allowed(url) or not 0<limit<=LIMIT or not 0<seconds<=60:
        raise ValueError('unapproved download')
    return isolated(Path(__file__).resolve(),seconds,json.dumps([url,limit]).encode())


if __name__=='__main__':
    try:
        sys.stdout.buffer.write(receive(*json.load(sys.stdin)))
    except (OSError,ValueError,http.client.HTTPException) as e:
        print('HTTP '+str(e.code) if isinstance(e,urllib.error.HTTPError) else type(e).__name__,file=sys.stderr)
        sys.exit(1)
