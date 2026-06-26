import sys
from src.logger import logger


def error_message_detail(error: Exception, error_detail: sys) -> str:
    _, _, exc_tb = error_detail.exc_info()

    if exc_tb is None:
        return str(error)

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno

    error_message = (
        f"Error occurred in file [{file_name}] "
        f"at line [{line_number}] "
        f"with message: [{str(error)}]"
    )

    return error_message


class FakeJobException(Exception):
    def __init__(self, error: Exception, error_detail: sys):
        super().__init__(str(error))
        self.error_message = error_message_detail(error, error_detail)
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message


if __name__ == "__main__":
    try:
        result = 10 / 0

    except Exception as e:
        raise FakeJobException(e, sys)