"""
Algorithm Registry - Central management for all SLR algorithms

Uses the Registry + Factory pattern to:
- Auto-discover algorithm modules from src/models/algorithms/
- Register algorithms by name
- Create algorithm instances by name + config
- List available algorithms with metadata

Usage:
    from src.models.algorithm_registry import AlgorithmRegistry
    
    # List all algorithms
    AlgorithmRegistry.list_algorithms()
    
    # Create a specific algorithm
    model = AlgorithmRegistry.create('inception_v3', num_classes=29)
    
    # Get algorithm info
    info = AlgorithmRegistry.get_info('inception_v3')
"""

import importlib
import pkgutil
from typing import Dict, List, Optional, Type
from pathlib import Path

import torch.nn as nn

from src.models.base_model import BaseModel
from src.utils.exceptions import ModelNotFoundError, ModelConfigError

# Methods required for registry compatibility
_REQUIRED_METHODS = ['get_name', 'get_input_type', 'get_input_size', 
                      'get_author_reference', 'get_description']


class AlgorithmRegistry:
    """
    Central registry of all available SLR algorithms.
    
    Algorithms register themselves using the @register decorator
    or are auto-discovered from the algorithms/ directory.
    """
    
    _registry: Dict[str, Type[BaseModel]] = {}
    _initialized: bool = False
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register an algorithm class.
        
        Usage:
            @AlgorithmRegistry.register('my_algorithm')
            class MyAlgorithm(BaseModel):
                ...
        """
        def decorator(model_class):
            # Accept BaseModel subclasses OR nn.Module subclasses
            # that implement the required interface methods
            is_base = issubclass(model_class, BaseModel)
            is_module = issubclass(model_class, nn.Module)
            has_interface = all(hasattr(model_class, m) for m in _REQUIRED_METHODS)
            
            if not (is_base or (is_module and has_interface)):
                raise TypeError(
                    f"'{model_class.__name__}' must extend BaseModel or nn.Module "
                    f"with required methods: {_REQUIRED_METHODS}"
                )
            cls._registry[name] = model_class
            return model_class
        return decorator
    
    @classmethod
    def _auto_discover(cls):
        """Auto-discover and import all algorithm modules"""
        if cls._initialized:
            return
        
        # Import the algorithms package to trigger registration
        algorithms_dir = Path(__file__).parent / 'algorithms'
        if algorithms_dir.exists():
            package_name = 'src.models.algorithms'
            try:
                package = importlib.import_module(package_name)
                for importer, modname, ispkg in pkgutil.iter_modules(
                    package.__path__, package.__name__ + '.'
                ):
                    try:
                        importlib.import_module(modname)
                    except ImportError as e:
                        print(f"⚠ Warning: Could not load algorithm '{modname}': {e}")
            except ImportError:
                pass
        
        # Also import the main mobilenet_lstm module
        try:
            importlib.import_module('src.models.mobilenet_lstm')
        except ImportError:
            pass
        
        cls._initialized = True
    
    @classmethod
    def create(cls, name: str, num_classes: int = 29, **kwargs) -> BaseModel:
        """
        Create an algorithm instance by name.
        
        Args:
            name: Algorithm identifier (e.g. 'inception_v3')
            num_classes: Number of output classes
            **kwargs: Additional algorithm-specific parameters
        
        Returns:
            Initialized BaseModel instance
        
        Raises:
            ModelNotFoundError: If algorithm name is not registered
            ModelConfigError: If configuration is invalid
        """
        cls._auto_discover()
        
        if name not in cls._registry:
            raise ModelNotFoundError(name, list(cls._registry.keys()))
        
        try:
            model_class = cls._registry[name]
            model = model_class(num_classes=num_classes, **kwargs)
            return model
        except TypeError as e:
            raise ModelConfigError(name, str(kwargs), str(e))
        except Exception as e:
            raise ModelConfigError(name, 'initialization', str(e))
    
    @classmethod
    def list_algorithms(cls) -> List[Dict]:
        """
        List all registered algorithms with metadata.
        
        Returns:
            List of dicts with algorithm info
        """
        cls._auto_discover()
        
        result = []
        for name, model_class in sorted(cls._registry.items()):
            result.append({
                'id': name,
                'name': model_class.get_name(),
                'author': model_class.get_author_reference(),
                'input_type': model_class.get_input_type(),
                'input_size': model_class.get_input_size(),
                'description': model_class.get_description()
            })
        return result
    
    @classmethod
    def get_info(cls, name: str) -> Dict:
        """Get detailed info about a specific algorithm"""
        cls._auto_discover()
        
        if name not in cls._registry:
            raise ModelNotFoundError(name, list(cls._registry.keys()))
        
        model_class = cls._registry[name]
        return {
            'id': name,
            'name': model_class.get_name(),
            'author': model_class.get_author_reference(),
            'description': model_class.get_description(),
            'input_type': model_class.get_input_type(),
            'input_size': model_class.get_input_size()
        }
    
    @classmethod
    def get_names(cls) -> List[str]:
        """Get list of all registered algorithm names"""
        cls._auto_discover()
        return sorted(cls._registry.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if an algorithm is registered"""
        cls._auto_discover()
        return name in cls._registry
    
    @classmethod
    def count(cls) -> int:
        """Get number of registered algorithms"""
        cls._auto_discover()
        return len(cls._registry)
    
    @classmethod
    def reset(cls):
        """Reset registry (useful for testing)"""
        cls._registry.clear()
        cls._initialized = False


def print_registry():
    """Print all registered algorithms in a formatted table"""
    algorithms = AlgorithmRegistry.list_algorithms()
    
    print(f"\n{'='*80}")
    print(f"{'REGISTERED ALGORITHMS':^80}")
    print(f"{'='*80}")
    print(f"  {'#':<4} {'ID':<20} {'Name':<25} {'Author':<20}")
    print(f"  {'-'*4} {'-'*20} {'-'*25} {'-'*20}")
    
    for i, algo in enumerate(algorithms, 1):
        print(f"  {i:<4} {algo['id']:<20} {algo['name']:<25} {algo['author']:<20}")
    
    print(f"\n  Total: {len(algorithms)} algorithms registered")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    print_registry()
