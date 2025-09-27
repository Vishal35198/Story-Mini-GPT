import logging
import os
from typing import Dict, Any

def setup_logging(log_config: Dict[str, Any]):
    log_dir = log_config.get('log_dir', './logs')
    os.makedirs(log_dir, exist_ok=True)
    
    log_level = getattr(logging, log_config.get('log_level', 'INFO').upper())
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    return logger