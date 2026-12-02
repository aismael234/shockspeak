import numpy as np
from speechbrain.inference.classifiers import EncoderClassifier
from torch import from_numpy


class LanguageDetectionModel:
    model: EncoderClassifier
    
    def __init__(self, model_name: str):
        language_model: EncoderClassifier | None = EncoderClassifier.from_hparams(source=model_name, savedir="tmp")
        if language_model is None:
            raise FileNotFoundError(f"The language detection model was not found. Verify the input string and try again. Model inputted: {model_name}")
        
        self.model = language_model
        

    def predict_language(self, audio: np.ndarray) -> tuple[str, float]:
        """_summary_

        Args:
            audio (np.ndarray): 1D tensor containing audio to be classified. For best model accuracy, use 16kHz sample rate mono audio.

        Returns:
            tuple[str, float]: a string containing both the predicted language and its abbreviation, as well as its associated score.
            
        Example:
        
            Input:
                language_detection_model: speechbrain.inference.classifiers.EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa", savedir="tmp")
                audio: [160000] (10s at 16kHz sample rate)
            
            Output:
                (en: English, 0.9867218732833862)
        """
        tensor = from_numpy(audio).to("cpu")
        prediction = self.model.classify_batch(tensor)
        predicted_language = prediction[3][0]
        predicted_score = prediction[1].exp().item()

        return (predicted_language, predicted_score)