"""
PIV Analyzer V3 - File Manager
==============================
Handles creation of timestamped output folders and file path management.

Output folder format: [HHhMM]-[JJ-MM-AAAA]
Example: 10h04-08-01-2026

All outputs are stored in the 'results/' directory.

Usage:
    from utils.file_manager import get_output_manager
    
    output = get_output_manager()
    output.create_run_folder()
    
    # Get path for saving files
    dashboard_path = output.get_path("dashboard.png")
    report_path = output.get_path("report.txt")
"""

import os
from datetime import datetime
from typing import Optional


# Default results folder name
RESULTS_FOLDER = "results"


class OutputManager:
    """
    Singleton manager for output folder creation and file path management.
    
    Creates a timestamped folder inside 'results/' for each analysis run.
    """
    
    _instance: Optional['OutputManager'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._output_folder: Optional[str] = None
        self._project_root: Optional[str] = None
    
    def set_project_root(self, project_root: str) -> None:
        """
        Set the project root directory.
        
        The 'results/' folder will be created inside this directory.
        
        Args:
            project_root: Absolute path to the project root.
        """
        self._project_root = os.path.abspath(project_root)
    
    def create_run_folder(self, timestamp: Optional[datetime] = None) -> str:
        """
        Create a new timestamped output folder for the current run.
        
        Format: results/[HHhMM]-[JJ-MM-AAAA] (e.g., results/10h04-08-01-2026)
        
        Args:
            timestamp: Optional datetime to use. Defaults to current time.
            
        Returns:
            Absolute path to the created folder.
        """
        if self._project_root is None:
            # Default to current working directory
            self._project_root = os.getcwd()
        
        if timestamp is None:
            timestamp = datetime.now()
        
        # Create results directory if it doesn't exist
        results_dir = os.path.join(self._project_root, RESULTS_FOLDER)
        os.makedirs(results_dir, exist_ok=True)
        
        # Format: HHhMM-JJ-MM-AAAA
        folder_name = timestamp.strftime("%Hh%M-%d-%m-%Y")
        
        self._output_folder = os.path.join(results_dir, folder_name)
        
        # Create timestamped folder
        os.makedirs(self._output_folder, exist_ok=True)
        
        return self._output_folder
    
    def get_path(self, filename: str) -> str:
        """
        Get the full path for a file in the current output folder.
        
        Args:
            filename: Name of the file (e.g., "dashboard.png").
            
        Returns:
            Full absolute path to the file.
            
        Raises:
            RuntimeError: If no output folder has been created yet.
        """
        if self._output_folder is None:
            raise RuntimeError(
                "No output folder created. Call create_run_folder() first."
            )
        
        return os.path.join(self._output_folder, filename)
    
    def get_output_folder(self) -> Optional[str]:
        """
        Get the current output folder path.
        
        Returns:
            Path to the output folder, or None if not created yet.
        """
        return self._output_folder
    
    def reset(self) -> None:
        """
        Reset the manager state for a new run.
        
        Useful for batch processing where multiple runs need separate folders.
        """
        self._output_folder = None
    
    @classmethod
    def reset_singleton(cls) -> None:
        """
        Reset the singleton instance. Primarily for testing purposes.
        """
        cls._instance = None


# Module-level convenience function
def get_output_manager() -> OutputManager:
    """
    Get the singleton OutputManager instance.
    
    Returns:
        The global OutputManager instance.
    """
    return OutputManager()
