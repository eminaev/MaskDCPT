from src.core.preprocessor import ImagePreprocessor
from src.preprocessors.none import NoPreprocessor
from src.preprocessors.clahe import ClahePreprocessor
from src.preprocessors.dcp import DcpPreprocessor
from src.preprocessors.gamma import GammaPreprocessor
from src.preprocessors.retinex import RetinexPreprocessor
from src.preprocessors.msrcr import MsrcrPreprocessor


PREPROCESSORS = {
    "none": NoPreprocessor,
    "clahe": ClahePreprocessor,
    "dcp": DcpPreprocessor,
    "gamma": GammaPreprocessor,
    "retinex": RetinexPreprocessor,
    "msrcr": MsrcrPreprocessor,
}


def get_preprocessor(name: str) -> ImagePreprocessor:
    if name not in PREPROCESSORS:
        raise ValueError(
            f"Unknown preprocessor: {name}. Available: {list(PREPROCESSORS)}"
        )

    return PREPROCESSORS[name]()