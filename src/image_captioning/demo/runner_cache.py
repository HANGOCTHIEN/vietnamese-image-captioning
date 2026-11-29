"""Giữ runner đã nạp theo thứ tự ưu tiên khi RAM hoặc VRAM không đủ."""
import gc
import os
from pathlib import Path

from .social_inference import MODELS, ROOT, load_runner, resolve

MIB = 1024 ** 2
LOAD_ORDER = ('clip_scst', 'transformer', 'attention_lstm', 'lstm')


def available_ram():
    """Bộ nhớ vật lý còn dùng được, tính theo byte."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in
                ('total', 'available', 'page_total', 'page_available',
                 'virtual_total', 'virtual_available', 'extended')
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    else:
        try:
            meminfo = Path('/proc/meminfo').read_text().splitlines()
            free = next(int(line.split()[1]) * 1024 for line in meminfo if line.startswith('MemAvailable:'))
            limit = Path('/sys/fs/cgroup/memory.max')
            if limit.is_file() and (cap := limit.read_text().strip()).isdigit():
                free = min(free, int(cap) - int(limit.with_name('memory.current').read_text()))
            return free
        except (OSError, StopIteration, ValueError):
            pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except (ImportError, OSError):
        return None


def fits(kind, checkpoint_size, device):
    import torch
    # Dự phòng cho allocator, tokenizer, ảnh và beam search. Checkpoint CNN có
    # thể gồm optimizer nên ước lượng theo dung lượng file mang tính bảo thủ.
    extra = 512 * MIB if kind == 'clip_scst' else 100 * MIB
    weight_budget = checkpoint_size + extra
    ram = available_ram()
    if ram is not None and ram < weight_budget * 1.5 + 1024 * MIB:
        return False
    if device == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        return free >= weight_budget + max(512 * MIB, total // 8)
    return True


def free_unused():
    gc.collect()
    # Tránh khởi tạo CUDA chỉ vì người dùng xóa cache khi chưa chạy trên GPU.
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def is_capacity_error(exc):
    import torch
    if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    if isinstance(exc, OSError) and getattr(exc, 'winerror', None) == 1455:
        return True
    message = str(exc).lower()
    return isinstance(exc, (RuntimeError, OSError)) and any(
        marker in message for marker in
        ('out of memory', "can't allocate memory", 'not enough memory', 'paging file', 'error 1455')
    )


class RunnerCache:
    """Studio giữ khóa trong suốt quá trình lấy runner và suy luận."""

    def __init__(self):
        self.items = {}

    def evict_lower(self, kind, *, device=None):
        """Giải phóng từ LSTM trở lên, chỉ xét các mô hình xếp sau kind."""
        for candidate in reversed(LOAD_ORDER[LOAD_ORDER.index(kind) + 1:]):
            entry = self.items.get(candidate)
            if entry is not None and (device is None or entry[1].device.type == device):
                del entry
                del self.items[candidate]
                free_unused()
                return True
        return False

    def clear(self):
        if self.items:
            self.items.clear()
            free_unused()

    def get(self, kind, settings):
        path = resolve(settings.paths.get(kind, MODELS[kind][1]).strip())
        st = path.stat()
        if kind == 'clip_scst':
            assets = settings.clip_name
        else:
            vocab = resolve(settings.vocab.strip()) if settings.vocab.strip() else ROOT / 'data/processed/vocab.json'
            stat = vocab.stat() if vocab.is_file() else None
            assets = (str(vocab), (stat.st_mtime_ns, stat.st_size) if stat else None)
        signature = (str(path), st.st_mtime_ns, st.st_size, settings.device, assets)
        entry = self.items.get(kind)
        if entry is not None:
            if entry[0] == signature:
                return entry[1]
            del entry
            del self.items[kind]
            free_unused()

        from image_captioning.engine.factory import select_device

        device = select_device(settings.device).type
        devices = ('cuda', 'cpu') if device == 'cuda' and settings.device == 'auto' else (device,)
        for target in devices:
            # Chỉ bỏ mô hình ưu tiên thấp hơn nếu cần thử nạp lại mô hình này.
            eviction_device = 'cuda' if target == 'cuda' else None
            while True:
                if not fits(kind, st.st_size, target):
                    if self.evict_lower(kind, device=eviction_device):
                        continue
                    break
                try:
                    runner = load_runner(kind, str(path), target, settings.vocab, settings.clip_name)
                except (RuntimeError, MemoryError, OSError) as exc:
                    if not is_capacity_error(exc):
                        raise
                else:
                    self.items[kind] = (signature, runner)
                    return runner
                # Bỏ tham chiếu đến traceback của lần nạp thất bại trước khi thử lại.
                free_unused()
                if not self.evict_lower(kind, device=eviction_device):
                    break

        raise MemoryError(f'Không đủ bộ nhớ để nạp {kind} vào cache ({"/".join(devices)}).')
