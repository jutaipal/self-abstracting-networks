"""One isolated HTTPS call. Read the request and secret from stdin, never argv."""
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from advice import _post

if __name__=='__main__':
    try:
        key,body=json.load(sys.stdin)
        result=_post(key,body.encode())
        json.dump(result,sys.stdout)
    except Exception as exc:
        print(str(exc) if re.fullmatch(r'HTTP [0-9]{3}',str(exc)) else type(exc).__name__,file=sys.stderr)
        sys.exit(1)
