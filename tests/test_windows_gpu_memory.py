import pytest

from jasna import windows_gpu_memory

LUID = bytes.fromhex("8f6a010000000000")


@pytest.fixture
def dxgi(monkeypatch):
    """A PC whose one display adapter has ``LUID``; records each time the adapters are listed and
    lets a test set the next answers (a budget and use, or the error DXGI raises)."""
    monkeypatch.setattr(windows_gpu_memory, "_adapters", {})
    listings = []
    answers = []

    def find_adapter(luid):
        listings.append(luid)
        return "adapter" if luid == LUID else None

    def query_video_memory(adapter):
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    monkeypatch.setattr(windows_gpu_memory, "_find_adapter", find_adapter)
    monkeypatch.setattr(windows_gpu_memory, "_query_video_memory", query_video_memory)
    return listings, answers


def test_polling_the_budget_lists_the_display_adapters_once(dxgi):
    listings, answers = dxgi
    answers += [(15, 3), (15, 4)]

    assert [windows_gpu_memory.process_video_memory(LUID) for _ in range(2)] == [(15, 3), (15, 4)]
    assert listings == [LUID]


def test_an_adapter_windows_does_not_list_has_no_budget(dxgi):
    assert windows_gpu_memory.process_video_memory(bytes(8)) is None


def test_the_adapter_is_found_again_after_dxgi_failed_on_it(dxgi):
    listings, answers = dxgi
    answers += [OSError("DXGI QueryVideoMemoryInfo failed (HRESULT 0x887A0005)"), (15, 3)]

    with pytest.raises(OSError, match="QueryVideoMemoryInfo"):
        windows_gpu_memory.process_video_memory(LUID)
    assert windows_gpu_memory.process_video_memory(LUID) == (15, 3)
    assert listings == [LUID, LUID]
