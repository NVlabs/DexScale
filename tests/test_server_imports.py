"""Discovery imports stay light while optional HTTP exports still work."""

import os
import subprocess
import sys
import textwrap


def _run(source: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_server_discovery_import_does_not_load_http_or_training_runtime() -> None:
    _run("""
        import sys
        from dex_scale.server import DexScaleServer, DexScaleSimWorkerRegistry
        assert DexScaleServer.__name__ == 'DexScaleServer'
        assert DexScaleSimWorkerRegistry.__name__ == 'DexScaleSimWorkerRegistry'
        assert 'dex_scale.server.http_api' not in sys.modules
        assert 'flask' not in sys.modules
        assert 'torch' not in sys.modules
        assert 'dex_rl' not in sys.modules
    """)


def test_http_public_export_resolves_current_class_after_reload() -> None:
    _run("""
        from importlib import reload
        import dex_scale.server as package
        from dex_scale.server import DexScaleServerHTTPAPI
        from dex_scale.server import http_api
        assert DexScaleServerHTTPAPI is http_api.DexScaleServerHTTPAPI
        assert 'DexScaleServerHTTPAPI' in package.__all__
        reload(http_api)
        assert http_api.DexScaleServerHTTPAPI is not DexScaleServerHTTPAPI
        assert package.DexScaleServerHTTPAPI is http_api.DexScaleServerHTTPAPI
        reload(package)
        assert package.DexScaleServerHTTPAPI is http_api.DexScaleServerHTTPAPI
    """)


def test_server_exports_without_optional_flask() -> None:
    _run("""
        import sys
        sys.modules['flask'] = None
        import dex_scale.server as package
        assert 'DexScaleServerHTTPAPI' not in package.__all__
        from dex_scale.server import *
        assert DexScaleServer is package.DexScaleServer
        assert DexScaleSimWorkerRegistry is package.DexScaleSimWorkerRegistry
    """)


def test_http_server_construction_keeps_startup_and_routes() -> None:
    _run("""
        from unittest.mock import patch
        from dex_scale.server import DexScaleServer, DexScaleServerHTTPAPI
        with patch('dex_scale.utils.warm_broker.WarmBroker') as warm, \
             patch('dex_scale.server.server.WorkerPoolManager'), \
             patch.object(DexScaleServerHTTPAPI, 'start') as start, \
             patch('dex_scale.server.server_registry.register'):
            server = DexScaleServer(enable_http=True, http_host='127.0.0.1', http_port=19099)
        warm.assert_called_once_with()
        assert isinstance(server.http_server, DexScaleServerHTTPAPI)
        start.assert_called_once_with()
        assert server.http_server.host == '127.0.0.1'
        assert server.http_server.port == 19099
        assert server.http_server.app.test_client().get('/health').status_code == 200
    """)
