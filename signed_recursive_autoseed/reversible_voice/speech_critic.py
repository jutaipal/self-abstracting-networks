"""External acoustic check with the English PocketSphinx model, ABI libpocketsphinx.so.3."""
import ctypes as C
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

VOWELS = dict(a='AA', e='EH', i='IY', o='OW', u='UW')
ONSETS = dict(l='L', r='R', m='M', w='W')


def bind(lib,name,result,*args):
    f = getattr(lib,name)
    f.restype = result
    f.argtypes = args
    return f


class Critic:
    """Isolated uniform alternatives. A fresh decoder prevents speaker adaptation carry-over."""
    def __init__(self, path, options):
        self.tmp = TemporaryDirectory()
        folder = Path(self.tmp.name)
        lex, grammar = folder/'phones.dict', folder/'choices.jsgf'
        self.log = folder/'decoder.log'
        lex.write_text(''.join(f'{k} {v}\n' for k,v in options.items()))
        grammar.write_text('#JSGF V1.0;\ngrammar choices;\npublic <choice> = '+
                           ' | '.join(options)+';\n')
        self.options = options
        self.args = ['critic','-hmm',str(path),'-dict',str(lex),'-jsgf',str(grammar),
                     '-logfn',str(self.log),'-samprate','16000','-cmn','batch',
                     '-remove_noise','no','-remove_silence','no','-bestpath','no']
        lib = C.CDLL('libpocketsphinx.so.3')
        P,I,S = C.c_void_p,C.c_int,C.c_char_p
        self.argdefs = bind(lib,'ps_args',P)
        self.parse = bind(lib,'cmd_ln_parse_r',P,P,P,I,C.POINTER(S),I)
        self.free_config = bind(lib,'cmd_ln_free_r',I,P)
        self.init = bind(lib,'ps_init',P,P)
        self.start = bind(lib,'ps_start_utt',I,P)
        self.process = bind(lib,'ps_process_raw',I,P,P,C.c_size_t,I,I)
        self.stop = bind(lib,'ps_end_utt',I,P)
        self.hyp = bind(lib,'ps_get_hyp',S,P,C.POINTER(C.c_int32))
        self.free = bind(lib,'ps_free',I,P)

    def __call__(self,x):
        if x.ndim!=1 or not np.isfinite(x).all() or np.max(abs(x))<1e-6:
            raise ValueError('expected nonempty audio, 16 kHz mono')
        pcm = np.pad(np.rint(26000*x/np.max(abs(x))).astype('<i2'),1600)
        argv = (C.c_char_p*len(self.args))(*(s.encode() for s in self.args))
        config = self.parse(None,self.argdefs(),len(argv),argv,1)
        if not config:
            raise RuntimeError('PocketSphinx configuration failed')
        try:
            ps = self.init(config)
            if not ps:
                raise RuntimeError(self.log.read_text()[-1200:])
            try:
                if (self.start(ps)<0 or self.process(ps,pcm.ctypes.data,len(pcm),0,1)<0
                        or self.stop(ps)<0):
                    raise RuntimeError(self.log.read_text()[-1200:])
                score = C.c_int32()
                word = self.hyp(ps,C.byref(score))
                # Count rejections as errors and keep their identity in the log.
                return word.decode() if word else '-'
            finally:
                self.free(ps)
        finally:
            self.free_config(config)

    def close(self):
        self.tmp.cleanup()
