"""Single-writer guard for continuation collection controllers (tested on macOS)."""
from pathlib import Path
import fcntl,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));import paths as _paths

def acquire(exclusive=True):
 path=_paths.STUDY/'.continuation_writers.lock';handle=open(path,'a+')
 try:fcntl.flock(handle,((fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB))
 except BlockingIOError:
  handle.close();raise RuntimeError('Another continuation writer is active; wait for it to finish before starting this phase')
 if exclusive:handle.seek(0);handle.truncate();handle.write(str(os.getpid())+'\n');handle.flush()
 return handle
