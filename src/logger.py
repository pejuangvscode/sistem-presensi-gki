"""
Logging System
Comprehensive logging system for attendance monitoring and debugging.
"""

import logging
import logging.handlers
import sys
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import json


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output"""
    
    # Color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m'      # Reset
    }
    
    def format(self, record):
        # Add color to levelname
        if record.levelname in self.COLORS:
            record.levelname = (
                self.COLORS[record.levelname] + 
                record.levelname + 
                self.COLORS['RESET']
            )
        
        return super().format(record)


class AttendanceLogger:
    """Comprehensive logging system for attendance system"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._default_config()
        self.loggers = {}
        
        # Ensure log directory exists
        log_dir = Path(self.config['file_path']).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup loggers
        self._setup_main_logger()
        self._setup_attendance_logger()
        self._setup_face_detection_logger()
        self._setup_error_logger()
        
        print(f"✓ Logging system initialized")
        print(f"  Main log: {self.config['file_path']}")
        print(f"  Level: {self.config['level']}")
    
    def _default_config(self) -> Dict[str, Any]:
        """Default logging configuration"""
        return {
            'level': 'INFO',
            'file_path': 'logs/attendance.log',
            'max_file_size_mb': 10,
            'backup_count': 5,
            'console_output': True,
            'format': '%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s',
            'date_format': '%Y-%m-%d %H:%M:%S'
        }
    
    def _setup_main_logger(self) -> None:
        """Setup main application logger"""
        logger = logging.getLogger('attendance_system')
        logger.setLevel(getattr(logging, self.config['level'].upper()))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # File handler with rotation
        file_handler = logging.handlers.RotatingFileHandler(
            self.config['file_path'],
            maxBytes=self.config['max_file_size_mb'] * 1024 * 1024,
            backupCount=self.config['backup_count'],
            encoding='utf-8'
        )
        
        file_formatter = logging.Formatter(
            self.config['format'],
            datefmt=self.config['date_format']
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # Console handler (if enabled)
        if self.config['console_output']:
            console_handler = logging.StreamHandler(sys.stdout)
            console_formatter = ColoredFormatter(
                '%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s',
                datefmt='%H:%M:%S'
            )
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
        
        self.loggers['main'] = logger
    
    def _setup_attendance_logger(self) -> None:
        """Setup attendance-specific logger"""
        logger = logging.getLogger('attendance_events')
        logger.setLevel(logging.INFO)
        
        # Attendance events log file
        attendance_log_path = Path(self.config['file_path']).parent / 'attendance_events.log'
        
        file_handler = logging.handlers.RotatingFileHandler(
            attendance_log_path,
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=10,
            encoding='utf-8'
        )
        
        # JSON format for structured logging
        formatter = logging.Formatter(
            '%(asctime)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Prevent propagation to root logger
        logger.propagate = False
        
        self.loggers['attendance'] = logger
    
    def _setup_face_detection_logger(self) -> None:
        """Setup face detection logger"""
        logger = logging.getLogger('face_detection')
        logger.setLevel(logging.DEBUG)
        
        # Face detection log file
        detection_log_path = Path(self.config['file_path']).parent / 'face_detection.log'
        
        file_handler = logging.handlers.RotatingFileHandler(
            detection_log_path,
            maxBytes=2 * 1024 * 1024,  # 2MB
            backupCount=3,
            encoding='utf-8'
        )
        
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.propagate = False
        self.loggers['face_detection'] = logger
    
    def _setup_error_logger(self) -> None:
        """Setup error-only logger"""
        logger = logging.getLogger('errors')
        logger.setLevel(logging.ERROR)
        
        # Error log file
        error_log_path = Path(self.config['file_path']).parent / 'errors.log'
        
        file_handler = logging.handlers.RotatingFileHandler(
            error_log_path,
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=5,
            encoding='utf-8'
        )
        
        formatter = logging.Formatter(
            '%(asctime)s | %(name)-20s | %(levelname)-8s | %(filename)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.propagate = False
        self.loggers['errors'] = logger
    
    def get_logger(self, name: str = 'main') -> logging.Logger:
        """Get logger by name"""
        if name in self.loggers:
            return self.loggers[name]
        else:
            # Return main logger as default
            return self.loggers['main']
    
    def log_attendance(self, person_name: str, person_id: int, confidence: float,
                      method: str = 'face_recognition', location: str = 'main_entrance',
                      additional_data: Dict[str, Any] = None) -> None:
        """
        Log attendance event in structured format
        
        Args:
            person_name: Name of person
            person_id: Person ID
            confidence: Recognition confidence
            method: Detection method used
            location: Location where detected
            additional_data: Additional metadata
        """
        event_data = {
            'event_type': 'attendance',
            'person_name': person_name,
            'person_id': person_id,
            'confidence': confidence,
            'method': method,
            'location': location,
            'timestamp': datetime.now().isoformat()
        }
        
        if additional_data:
            event_data.update(additional_data)
        
        # Log as JSON for easy parsing
        self.loggers['attendance'].info(json.dumps(event_data, ensure_ascii=False))
        
        # Also log to main logger
        self.loggers['main'].info(
            f"ATTENDANCE | {person_name} | confidence: {confidence:.3f} | method: {method} | location: {location}"
        )
    
    def log_face_detection(self, num_faces: int, detection_time_ms: float,
                          method: str, frame_size: tuple,
                          additional_info: Dict[str, Any] = None) -> None:
        """
        Log face detection event
        
        Args:
            num_faces: Number of faces detected
            detection_time_ms: Detection time in milliseconds
            method: Detection method used
            frame_size: Frame dimensions (width, height)
            additional_info: Additional information
        """
        info = f"DETECTION | {num_faces} faces | {detection_time_ms:.1f}ms | {method} | frame: {frame_size}"
        
        if additional_info:
            info += f" | extra: {additional_info}"
        
        self.loggers['face_detection'].debug(info)
    
    def log_unknown_face(self, num_frames: int, tracking_id: str = None,
                        save_location: str = None) -> None:
        """Log unknown face detection"""
        info = f"UNKNOWN_FACE | frames: {num_frames}"
        
        if tracking_id:
            info += f" | tracking_id: {tracking_id}"
        
        if save_location:
            info += f" | saved_to: {save_location}"
        
        self.loggers['main'].info(info)
        self.loggers['attendance'].info(json.dumps({
            'event_type': 'unknown_face',
            'num_frames': num_frames,
            'tracking_id': tracking_id,
            'save_location': save_location,
            'timestamp': datetime.now().isoformat()
        }))
    
    def log_system_start(self, config_info: Dict[str, Any]) -> None:
        """Log system startup"""
        self.loggers['main'].info("="*60)
        self.loggers['main'].info("SISTEM PRESENSI GKI KARAWACI - STARTING")
        self.loggers['main'].info("="*60)
        
        for key, value in config_info.items():
            self.loggers['main'].info(f"CONFIG | {key}: {value}")
        
        self.loggers['main'].info("-"*60)
    
    def log_system_stop(self) -> None:
        """Log system shutdown"""
        self.loggers['main'].info("-"*60)
        self.loggers['main'].info("SISTEM PRESENSI GKI KARAWACI - STOPPING")
        self.loggers['main'].info("="*60)
    
    def log_error(self, error: Exception, context: str = None, 
                 additional_data: Dict[str, Any] = None) -> None:
        """
        Log error with context
        
        Args:
            error: Exception object
            context: Context where error occurred
            additional_data: Additional error data
        """
        import traceback
        
        error_info = {
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context,
            'timestamp': datetime.now().isoformat()
        }
        
        if additional_data:
            error_info.update(additional_data)
        
        # Log to error logger
        error_msg = f"ERROR | {context or 'Unknown'} | {type(error).__name__}: {error}"
        self.loggers['errors'].error(error_msg)
        self.loggers['errors'].error(f"Traceback:\n{traceback.format_exc()}")
        
        # Log to main logger (without traceback)
        self.loggers['main'].error(error_msg)
    
    def log_performance(self, operation: str, duration_ms: float, 
                       success: bool = True, details: Dict[str, Any] = None) -> None:
        """
        Log performance metrics
        
        Args:
            operation: Name of operation
            duration_ms: Duration in milliseconds
            success: Whether operation succeeded
            details: Additional performance details
        """
        status = "SUCCESS" if success else "FAILED"
        msg = f"PERFORMANCE | {operation} | {duration_ms:.1f}ms | {status}"
        
        if details:
            msg += f" | {details}"
        
        self.loggers['main'].info(msg)
    
    def log_camera_event(self, event_type: str, details: str = None) -> None:
        """Log camera-related events"""
        msg = f"CAMERA | {event_type}"
        if details:
            msg += f" | {details}"
        
        self.loggers['main'].info(msg)
    
    def log_database_event(self, operation: str, details: str = None, 
                          success: bool = True) -> None:
        """Log database operations"""
        status = "SUCCESS" if success else "FAILED"
        msg = f"DATABASE | {operation} | {status}"
        
        if details:
            msg += f" | {details}"
        
        level = logging.INFO if success else logging.ERROR
        self.loggers['main'].log(level, msg)
    
    def get_log_summary(self, hours: int = 24) -> Dict[str, Any]:
        """
        Get log summary for the last N hours
        
        Args:
            hours: Number of hours to analyze
            
        Returns:
            Summary statistics
        """
        try:
            # This is a simplified version - in production you might want
            # to use a proper log analysis tool
            
            summary = {
                'period_hours': hours,
                'total_attendance': 0,
                'unique_people': set(),
                'errors': 0,
                'warnings': 0,
                'unknown_faces': 0,
                'performance_issues': 0
            }
            
            # Read attendance events log
            attendance_log_path = Path(self.config['file_path']).parent / 'attendance_events.log'
            
            if attendance_log_path.exists():
                cutoff_time = datetime.now().timestamp() - (hours * 3600)
                
                with open(attendance_log_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            # Parse timestamp
                            timestamp_str = line.split(' | ')[0]
                            timestamp = datetime.fromisoformat(timestamp_str).timestamp()
                            
                            if timestamp >= cutoff_time:
                                # Parse JSON data
                                json_data = line.split(' | ', 1)[1].strip()
                                data = json.loads(json_data)
                                
                                if data.get('event_type') == 'attendance':
                                    summary['total_attendance'] += 1
                                    summary['unique_people'].add(data.get('person_name'))
                                elif data.get('event_type') == 'unknown_face':
                                    summary['unknown_faces'] += 1
                        
                        except (ValueError, json.JSONDecodeError, IndexError):
                            continue
            
            # Convert set to count
            summary['unique_people'] = len(summary['unique_people'])
            
            return summary
        
        except Exception as e:
            self.log_error(e, "get_log_summary")
            return {'error': str(e)}


# Global logger instance
_logger_instance: Optional[AttendanceLogger] = None


def initialize_logging(config: Optional[Dict[str, Any]] = None) -> AttendanceLogger:
    """
    Initialize global logging system
    
    Args:
        config: Optional logging configuration
        
    Returns:
        AttendanceLogger instance
    """
    global _logger_instance
    _logger_instance = AttendanceLogger(config)
    return _logger_instance


def get_logger(name: str = 'main') -> logging.Logger:
    """
    Get logger instance
    
    Args:
        name: Logger name ('main', 'attendance', 'face_detection', 'errors')
        
    Returns:
        Logger instance
    """
    global _logger_instance
    
    if _logger_instance is None:
        _logger_instance = AttendanceLogger()
    
    return _logger_instance.get_logger(name)


def log_attendance(person_name: str, person_id: int, confidence: float, **kwargs) -> None:
    """Convenience function to log attendance"""
    global _logger_instance
    
    if _logger_instance is None:
        _logger_instance = AttendanceLogger()
    
    _logger_instance.log_attendance(person_name, person_id, confidence, **kwargs)


def log_error(error: Exception, context: str = None, **kwargs) -> None:
    """Convenience function to log errors"""
    global _logger_instance
    
    if _logger_instance is None:
        _logger_instance = AttendanceLogger()
    
    _logger_instance.log_error(error, context, **kwargs)


if __name__ == "__main__":
    # Test logging system
    print("Testing logging system...")
    
    # Initialize logger
    logger_system = initialize_logging({
        'level': 'DEBUG',
        'file_path': 'test_logs/attendance.log',
        'console_output': True
    })
    
    # Test different log types
    main_logger = get_logger('main')
    main_logger.info("Testing main logger")
    
    # Test attendance logging
    log_attendance("John Doe", 1, 0.95, method="mobilefacenet", location="main_entrance")
    
    # Test error logging
    try:
        raise ValueError("Test error")
    except ValueError as e:
        log_error(e, "test_context")
    
    # Test face detection logging
    logger_system.log_face_detection(2, 15.5, "mtcnn", (640, 480))
    
    # Test unknown face logging
    logger_system.log_unknown_face(15, "track_001", "/path/to/unknown")
    
    # Test performance logging
    logger_system.log_performance("face_recognition", 25.3, True, {"num_faces": 2})
    
    print("✅ Logging test completed!")
    print("Check test_logs/ directory for log files")