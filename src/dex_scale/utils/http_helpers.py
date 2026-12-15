"""
HTTP helpers for DexScaleServer and DexScaleSimWorker APIs.

Provides common utilities for:
- JSON response formatting
- Error handling
- Request validation
- CORS setup
"""

from typing import Dict, Any, Optional, Tuple, Union
from functools import wraps
import traceback
import time


def api_response(
    status: str,
    message: str = None,
    status_code: int = 200,
    include_timestamp: bool = True,
    **kwargs
) -> Tuple[Dict, int]:
    """
    Create a standardized API response.
    
    Args:
        status: Response status ("success", "error", etc.)
        message: Optional message
        status_code: HTTP status code (default: 200)
        include_timestamp: Whether to include timestamp (default: True)
        **kwargs: Additional fields to include in response
        
    Returns:
        Tuple of (response_dict, status_code) for Flask
        
    Example:
        >>> api_response("success", "Task completed", task_id=123)
        ({'status': 'success', 'message': 'Task completed', 'task_id': 123, 'timestamp': 1699...}, 200)
    """
    response = {"status": status}
    
    if message:
        response["message"] = message
    
    if include_timestamp:
        response["timestamp"] = time.time()
    
    response.update(kwargs)
    return response, status_code


def success(message: str = None, **kwargs) -> Tuple[Dict, int]:
    """Shorthand for success response."""
    return api_response("success", message or "Success", 200, **kwargs)


def error(message: str, status_code: int = 400, **kwargs) -> Tuple[Dict, int]:
    """Shorthand for error response."""
    return api_response("error", message, status_code, **kwargs)


def not_found(message: str = "Resource not found", **kwargs) -> Tuple[Dict, int]:
    """Shorthand for 404 not found response."""
    return api_response("error", message, 404, **kwargs)


def bad_request(message: str, **kwargs) -> Tuple[Dict, int]:
    """Shorthand for 400 bad request response."""
    return api_response("error", message, 400, **kwargs)


def handle_exceptions(func):
    """
    Decorator to handle exceptions in API endpoints.
    
    Catches all exceptions and returns appropriate error responses.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ValueError as e:
            return bad_request(str(e))
        except FileNotFoundError as e:
            return not_found(str(e))
        except PermissionError as e:
            return error(str(e), status_code=403)
        except TimeoutError as e:
            return error(str(e), status_code=408)
        except Exception as e:
            tb = traceback.format_exc()
            return error(
                f"Internal server error: {str(e)}",
                status_code=500,
                traceback=tb
            )
    return wrapper


def validate_required_fields(data: Dict, required_fields: list) -> Optional[str]:
    """
    Validate that required fields are present in request data.
    
    Args:
        data: Request data dictionary
        required_fields: List of required field names
        
    Returns:
        Error message if validation fails, None otherwise
    """
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return f"Missing required fields: {', '.join(missing_fields)}"
    return None


def validate_request_json(func):
    """
    Decorator to validate that request has JSON content type and data.
    
    Use this decorator on endpoints that expect JSON input.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        from flask import request
        
        if not request.is_json:
            return error("Content-Type must be application/json", status_code=415)
        
        if not request.json:
            return bad_request("Request body must contain valid JSON")
        
        return func(*args, **kwargs)
    return wrapper


def get_request_json(required_fields: Optional[list] = None) -> Union[Dict, Tuple[Dict, int]]:
    """
    Get JSON from request and optionally validate required fields.
    
    Args:
        required_fields: Optional list of required field names
        
    Returns:
        Request JSON data if valid, or error response tuple
        
    Example:
        >>> data = get_request_json(['task', 'num_envs'])
        >>> if isinstance(data, tuple): return data  # Error response
        >>> # Use data...
    """
    from flask import request
    
    if not request.is_json:
        return error("Content-Type must be application/json", status_code=415)
    
    data = request.get_json()
    if not data:
        return bad_request("Request body must contain valid JSON")
    
    if required_fields:
        error_msg = validate_required_fields(data, required_fields)
        if error_msg:
            return bad_request(error_msg)
    
    return data


def jsonify_response(data: Dict, status_code: int = 200):
    """
    Create a Flask jsonify response with status code.
    
    Args:
        data: Response data dictionary
        status_code: HTTP status code
        
    Returns:
        Flask response object
    """
    from flask import jsonify
    response = jsonify(data)
    response.status_code = status_code
    return response


def setup_cors(app, allowed_origins: str = "*"):
    """
    Setup CORS for a Flask app.
    
    Args:
        app: Flask application
        allowed_origins: Allowed origins for CORS (default: *)
    """
    @app.after_request
    def after_request(response):
        response.headers.add('Access-Control-Allow-Origin', allowed_origins)
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
        response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
        return response


# Common response patterns
def health_check(pid: int = None, **kwargs):
    """Standard health check response."""
    import os
    response_data = {'health': 'healthy'}  # Renamed from 'status' to avoid conflict
    if pid is None:
        response_data['pid'] = os.getpid()
    else:
        response_data['pid'] = pid
    response_data.update(kwargs)
    return success(**response_data)

