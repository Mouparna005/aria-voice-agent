import os, shutil, sys
from huggingface_hub import scan_cache_dir
names = sys.argv[1:] or ["indic-conformer", "parakeet"]
done, size = 0, 0
for repo in scan_cache_dir().repos:
    if not any(n in repo.repo_id for n in names):
        continue
    for rev in repo.revisions:
        for f in rev.files:
            p = str(f.file_path)
            if os.path.islink(p):
                target = os.path.realpath(p)
                os.remove(p)
                shutil.copy2(target, p)
                done += 1
                size += os.path.getsize(p)
        print(f"{repo.repo_id}: snapshot {rev.commit_hash[:8]} checked")
print(f"Replaced {done} links with real files ({size / 1e9:.2f} GB)")
