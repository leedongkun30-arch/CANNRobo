"""Add C++ dispatcher graph events to H1's Python graph guard."""
import time


def install(h):
    class Guard(h.GraphGuard):
        def __init__(self,*args):
            super().__init__(*args)
            import p6a_cpp_trajopt,p6b_cpp_direct,p7a_cpp_prm
            self.modules=(p6a_cpp_trajopt,p6b_cpp_direct,p7a_cpp_prm)
            self.measured={m.__name__:dict(captures=0,replays=0) for m in self.modules}

        def measure(self,fn,sync):
            sync()
            native=[m.h2_counts() for m in self.modules]
            prev=self.total.copy()
            self.active=True
            try:
                start=time.perf_counter_ns()
                result=fn()
                sync()
                wall=(time.perf_counter_ns()-start)/1e6
            finally:
                self.active=False
            for m,before in zip(self.modules,native):
                for k,old,new in zip(('captures','replays'),before,m.h2_counts()):
                    self.total[k]+=new-old
                    self.measured[m.__name__][k]+=new-old
            delta={k:self.total[k]-prev[k] for k in prev}
            h.require(delta['replays']>0 and not delta['captures'] and not delta['fallbacks'],
                      f'H2_GRAPH_STOP {delta}')
            return result,wall,delta
    h.GraphGuard=Guard
