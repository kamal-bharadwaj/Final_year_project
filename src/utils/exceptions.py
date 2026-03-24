"""
Centralized Error Handling for Multi-Algorithm SLR System

Custom exception classes with meaningful error messages
for algorithm loading, dataset handling, and inference.
"""


class SLRBaseError(Exception):
    """Base exception for all SLR errors"""
    def __init__(self, message, details=None):
        self.details = details
        super().__init__(message)


class ModelNotFoundError(SLRBaseError):
    """Raised when requested algorithm is not in the registry"""
    def __init__(self, model_name, available_models=None):
        msg = f"Algorithm '{model_name}' not found in registry."
        if available_models:
            msg += f" Available: {', '.join(available_models)}"
        super().__init__(msg)


class ModelLoadError(SLRBaseError):
    """Raised when model weights fail to load"""
    def __init__(self, model_name, path=None, reason=None):
        msg = f"Failed to load model '{model_name}'"
        if path:
            msg += f" from '{path}'"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class ModelConfigError(SLRBaseError):
    """Raised when model configuration is invalid"""
    def __init__(self, model_name, param, reason=None):
        msg = f"Invalid config for '{model_name}': parameter '{param}'"
        if reason:
            msg += f" - {reason}"
        super().__init__(msg)


class DatasetError(SLRBaseError):
    """Raised for dataset loading/format issues"""
    def __init__(self, message, path=None):
        if path:
            message += f" (path: {path})"
        super().__init__(message)


class InferenceError(SLRBaseError):
    """Raised during runtime prediction failures"""
    pass


class TrainingError(SLRBaseError):
    """Raised during training failures"""
    def __init__(self, message, epoch=None):
        if epoch is not None:
            message = f"[Epoch {epoch}] {message}"
        super().__init__(message)


class ConfigError(SLRBaseError):
    """Raised for invalid configuration values"""
    def __init__(self, key, value, expected=None):
        msg = f"Invalid config: '{key}' = '{value}'"
        if expected:
            msg += f". Expected: {expected}"
        super().__init__(msg)
