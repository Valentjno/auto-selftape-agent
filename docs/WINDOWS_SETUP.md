# Windows host setup

The GPU driver lives **only on Windows**. Never install a Linux NVIDIA
driver inside WSL — WSL2 exposes the Windows driver to the guest.

1. Install/update the NVIDIA driver on Windows (GeForce/Game Ready or
   Studio driver from nvidia.com).
2. Install WSL2 with Ubuntu 24.04, from an elevated PowerShell:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

3. Open Ubuntu, update it, and install ffmpeg manually:

   ```bash
   sudo apt update && sudo apt install -y ffmpeg
   ```

4. In the repo, run the WSL install script and check the GPU:

   ```bash
   bash scripts/install_wsl.sh
   source .venv/bin/activate
   auto-selftape doctor          # expect: CUDA available True, GPU named
   nvidia-smi                    # optional cross-check inside WSL
   ```

   If `doctor` shows `CUDA available False`, check the Windows driver
   and `wsl --update` on the Windows side, then retry. CPU fallback
   works without a GPU (much slower).
