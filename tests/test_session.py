import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"model"))
import pipeline as p


def check():
    assert p.inference_transport(None,False,False,False)=="upload"
    assert p.inference_transport("base",False,False,False)=="base"
    for flags in ((True,False,False),(False,True,False),(False,False,True)):
        assert p.inference_transport(None,*flags) is None
    def fake(count,offset,single=False):
        for _ in range(count):
            yield dict(client_pid=1,server_pid=2)
    with patch.object(p,"run_session",side_effect=fake) as run:
        records = list(p.stream_metrics(872,True,single=True))
        run.assert_called_once_with(872,0,single=True)
        assert len(records)==872 and all(r["session_start"]==0 for r in records)
        run.reset_mock()
        assert len(list(p.stream_metrics(25,True)))==25
        assert [c.args for c in run.call_args_list]==[(12,0),(12,12),(1,24)]
    def changed(count,offset,single=False):
        yield dict(client_pid=1,server_pid=2)
        yield dict(client_pid=1,server_pid=3)
    with patch.object(p,"run_session",side_effect=changed):
        try:
            list(p.stream_metrics(2,True,single=True))
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted PID change")
    print("PASS single session, PID continuity, legacy chunks")


if __name__=="__main__":
    check()
