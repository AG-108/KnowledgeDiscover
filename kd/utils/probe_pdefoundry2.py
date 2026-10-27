# probe_pdefoundry2.py
# 依赖: pip install h5py fsspec aiohttp requests numpy
import re, json, sys
import numpy as np
import h5py, requests, fsspec

BASE = "http://data-download.obs.cn-northeast-227.dlaicc.com/dedalus_v5.1/"
CANDIDATES = [  # 全部摘自官方 download/*.sh
    "inv/dedalus_v5.1_inv_DiffConvecReac2D_hom_cU1_k1e-03_0.01_seed1.hdf5",
    "inv/dedalus_v5.1_inv_Wave2D_inhom_cU1_k1e-02_4_num10_samples100_fwi_seed2.hdf5",
    "DiffConvecReac2D/dedalus_v5.1_DiffConvecReac2D_hom_cU1_k1e-03_0.01_seed1.hdf5",
    "Wave2D/dedalus_v5.1_Wave2D_hom_npX_sJ3_cU1_k1e-02_4_seed1.hdf5",
    "MCompn2D/dedalus_v5.1_MCompn2D_hom_nv2_cU1_k1e-03_0.01_seed1.hdf5",
]
# 只是"可疑关键词"，不是已知字段名
KEYWORDS = re.compile(r"coef|arg|latex|term|pde|meta|param|bc|ic|bound|init|"
                      r"field|type|source|sol|coord", re.I)

def head_info():
    rows = []
    for rel in CANDIDATES:
        url = BASE + rel
        try:
            r = requests.head(url, allow_redirects=True, timeout=20)
            size = int(r.headers.get("Content-Length", -1))
            rng = r.headers.get("Accept-Ranges", "?")
            rows.append((rel, size, rng, r.status_code))
            print(f"{r.status_code}  {size/2**30:8.2f} GiB  ranges={rng}  {rel}")
        except Exception as e:
            print("HEAD 失败:", rel, e)
    return rows

def describe(f, out):
    def fmt_attrs(obj):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else
                    v.decode() if isinstance(v, bytes) else v)
                for k, v in obj.attrs.items()}

    out["/"] = {"kind": "group", "attrs": fmt_attrs(f)}
    print("[G] / attrs:", out["/"]["attrs"])

    def visitor(name, obj):
        hit = bool(KEYWORDS.search(name))
        flag = "  <-- 关键词命中" if hit else ""
        if isinstance(obj, h5py.Dataset):
            info = {"kind": "dataset", "shape": obj.shape,
                    "dtype": str(obj.dtype), "attrs": fmt_attrs(obj)}
            print(f"[D] {name}  shape={obj.shape}  dtype={obj.dtype}{flag}")
            # 只读很小的切片，避免远程拉大量数据
            try:
                if obj.size <= 64:
                    info["preview"] = repr(obj[()])[:500]
                elif obj.ndim >= 1 and int(np.prod(obj.shape[1:])) <= 64:
                    info["preview"] = repr(obj[:2])[:500]
                if "preview" in info:
                    print("      preview:", info["preview"])
            except Exception as e:
                info["preview_err"] = str(e)
        else:
            info = {"kind": "group", "attrs": fmt_attrs(obj)}
            print(f"[G] {name}/{flag}")
        for k, v in info["attrs"].items():
            print(f"      @{k} = {str(v)[:300]}")
        out[name] = info
    f.visititems(visitor)

def probe(path_or_url):
    out = {}
    if path_or_url.startswith("http"):
        fs = fsspec.filesystem("http")
        with fs.open(path_or_url, "rb", block_size=2**20) as fobj:
            with h5py.File(fobj, "r") as f:
                describe(f, out)
    else:
        with h5py.File(path_or_url, "r") as f:
            describe(f, out)
    tag = path_or_url.rsplit("/", 1)[-1].replace(".hdf5", "")
    with open(f"schema_{tag}.json", "w") as fp:
        json.dump(out, fp, indent=2, ensure_ascii=False, default=str)
    print(f"\n结构已保存到 schema_{tag}.json")

if __name__ == "__main__":
    if len(sys.argv) > 1:          # 用法: python probe.py 本地文件或URL
        probe(sys.argv[1])
    else:
        rows = [r for r in head_info() if r[3] == 200 and r[1] > 0]
        rows.sort(key=lambda r: r[1])
        if rows:
            rel, size, rng, _ = rows[0]
            print(f"\n最小文件: {rel} ({size/2**30:.2f} GiB)")
            if rng == "bytes":
                print("服务器支持 Range，尝试远程只读元数据 ...")
                probe(BASE + rel)
            else:
                print("不支持 Range，请先下载:\n  wget -c " + BASE + rel)
