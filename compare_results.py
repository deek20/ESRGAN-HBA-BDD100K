import re, numpy as np, os

def read_metrics(fp):
    psnr,ssim=[],[]
    if not os.path.exists(fp): return 0,0
    for line in open(fp):
        m=re.search(r"PSNR=(\d+\.\d+), SSIM=(\d+\.\d+)",line)
        if m: psnr.append(float(m.group(1))); ssim.append(float(m.group(2)))
    return (np.mean(psnr),np.mean(ssim)) if psnr else (0,0)

def main():
    base="results"
    psnr_e,ssim_e=read_metrics(f"{base}/ESRGAN/metrics.txt")
    psnr_h,ssim_h=read_metrics(f"{base}/ESRGAN_HBA/metrics.txt")
    out=f"{base}/summary_comparison.txt"
    with open(out,"w") as f:
        f.write("=============================================\n")
        f.write(" ESRGAN vs ESRGAN + HBA PERFORMANCE SUMMARY\n")
        f.write("=============================================\n\n")
        f.write(f"ESRGAN       → PSNR: {psnr_e:.2f}, SSIM: {ssim_e:.4f}\n")
        f.write(f"ESRGAN + HBA → PSNR: {psnr_h:.2f}, SSIM: {ssim_h:.4f}\n\n")
        msg="✅ Improved both!" if psnr_h>psnr_e and ssim_h>ssim_e else "⚙️ Check tuning."
        f.write(msg+"\n")
    print(open(out).read())

if __name__=="__main__": main()
