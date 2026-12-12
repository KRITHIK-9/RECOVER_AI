from abc import ABC, abstractmethod
from typing import Dict, Any

class PaymentProvider(ABC):
    
    @abstractmethod
    def execute_action(self, action: str, transaction_data: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
        """
        Executes a recovery action (e.g. RETRY_PAYMENT, SWITCH_GATEWAY, REAUTHENTICATE, REQUEST_NEW_PAYMENT_METHOD, NO_ACTION).
        Returns result dict containing status, recovered_amount, message, and metadata.
        """
        pass

    @abstractmethod
    def check_status(self, transaction_id: str) -> Dict[str, Any]:
        """
        Checks current status of transaction.
        """
        pass
