"""Cross-platform memory measurement utilities."""
import psutil
import os


def get_peak_memory() -> float:
    """
    Get peak memory usage in MB (cross-platform).
    
    Returns:
        Peak RSS (Resident Set Size) in megabytes
    """
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    # RSS in bytes, convert to MB
    return mem_info.rss / (1024 ** 2)


def get_memory_info() -> dict:
    """
    Get detailed memory information.
    
    Returns:
        Dictionary with memory statistics
    """
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    
    return {
        'rss_mb': mem_info.rss / (1024 ** 2),
        'vms_mb': mem_info.vms / (1024 ** 2),
        'percent': process.memory_percent(),
    }
