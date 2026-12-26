import argparse
import json
import platform
import time
from pathlib import Path
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def measure(fn, sync, repeats, warmup):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        times.append((time.perf_counter() - start) * 1000)
        del result
    return sum(times) / len(times)


def cpu_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


@torch.inference_mode()
def run(sizes=(32,64,128,256,512,1024,2048,4096), repeats=20, warmup=5, output='output', cpu_only=False, threads=None):
    if not sizes or min(sizes)<1 or repeats<1 or warmup<0:
        raise ValueError('Positive sizes/repeats and nonnegative warmup required')
    if threads is not None:
        torch.set_num_threads(threads)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')
    gpu = torch.cuda.is_available() and not cpu_only
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        print('CUDA unavailable or disabled: CPU-only results; no GPU comparison.')
    out = Path(output)
    (out/'figures').mkdir(parents=True, exist_ok=True)
    env = dict(cpu=cpu_name(), gpu=torch.cuda.get_device_name(0) if gpu else None, cuda=torch.version.cuda, torch=str(torch.__version__), python=platform.python_version(), cpu_threads=torch.get_num_threads(), dtype='float32', seed=42, repeats=repeats, warmup=warmup, sizes=list(sizes), platform=platform.platform())
    print(json.dumps(env, indent=2))
    (out/'environment.json').write_text(json.dumps(env,indent=2), encoding='utf-8')
    rows=[]
    for n in sizes:
        a,b = torch.rand(n,n),torch.rand(n,n)
        cpu_ms=measure(lambda: a@b, lambda: None, repeats,warmup)
        row=dict(size=n,cpu_ms=cpu_ms,cpu_gflops=2*n**3/(cpu_ms*1e6))
        if gpu:
            ag,bg=a.cuda(),b.cuda()
            sync=torch.cuda.synchronize
            gpu_ms=measure(lambda: ag@bg,sync,repeats,warmup)
            e2e=measure(lambda: (a.cuda()@b.cuda()).cpu(),sync,repeats,warmup)
            ref=a@b
            actual=(ag@bg).cpu()
            error=(ref-actual).abs()
            row.update(gpu_ms=gpu_ms,gpu_e2e_ms=e2e,speedup=cpu_ms/gpu_ms,speedup_e2e=cpu_ms/e2e,gpu_gflops=2*n**3/(gpu_ms*1e6),gpu_e2e_gflops=2*n**3/(e2e*1e6),max_abs_error=error.max().item(),mean_abs_error=error.mean().item(),allclose=torch.allclose(ref,actual,rtol=1e-4,atol=1e-4))
            del ag,bg,ref,actual,error
        rows.append(row)
        print(row)
    df=pd.DataFrame(rows)
    df.to_csv(out/'benchmark_results.csv',index=False)
    plots=[('execution_time','Execution time (ms)', [('cpu_ms','CPU'),('gpu_ms','GPU compute'),('gpu_e2e_ms','GPU end-to-end')]),('gflops','Effective GFLOPS',[('cpu_gflops','CPU'),('gpu_gflops','GPU compute'),('gpu_e2e_gflops','GPU end-to-end')])]
    if gpu:
        plots.append(('speedup','Speedup (CPU / GPU)', [('speedup','GPU compute'),('speedup_e2e','GPU end-to-end')]))
    else:
        (out/'figures'/'speedup.png').unlink(missing_ok=True)
    for name,ylabel,series in plots:
        fig,ax=plt.subplots(figsize=(8,5))
        for col,label in series:
            if col in df: ax.plot(df['size'],df[col],marker='o',label=label)
        ax.set_xscale('log',base=2)
        ax.set_xticks(list(sizes),labels=[str(n) for n in sizes])
        if name=='execution_time': ax.set_yscale('log')
        if name=='speedup': ax.axhline(1,linestyle='--',color='gray',label='Equal performance')
        ax.set(xlabel='Matrix dimension N',ylabel=ylabel,title=ylabel+' vs matrix size')
        ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(out/'figures'/f'{name}.png',dpi=160); plt.close(fig)
    return df


if __name__=='__main__':
    p=argparse.ArgumentParser(description='CPU/GPU FP32 matrix multiplication benchmark')
    p.add_argument('--sizes',nargs='+',type=int,default=[32,64,128,256,512,1024,2048,4096])
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--output',default='output')
    p.add_argument('--cpu-only',action='store_true')
    p.add_argument('--threads',type=int)
    run(**vars(p.parse_args()))
