class BackendError(RuntimeError):
    pass


class BackendNotFoundError(BackendError):
    def __init__(self, backend_name: str, reason: str | None = None):
        self.backend_name = backend_name
        suffix = f": {reason}" if reason else ""
        super().__init__(f"Backend '{backend_name}' is not available{suffix}")


class BackendNotImplementedError(BackendError):
    def __init__(self, backend_name: str, func_name: str):
        self.backend_name, self.func_name = backend_name, func_name
        super().__init__(f"Backend '{backend_name}' does not implement '{func_name}'")


class NoCapableBackendError(BackendError):
    def __init__(self, func_name: str, failures: dict[str, str]):
        self.func_name, self.failures = func_name, failures
        detail = "; ".join(f"{key}: {value}" for key, value in failures.items())
        super().__init__(f"No backend can handle '{func_name}': {detail}" if failures
                         else f"No backend available for '{func_name}'")
