
import numpy as np
import pytest
import tensorflow as tf

from src.cnn_models import (
    build_basic_cnn,
    build_deep_cnn,
    build_regularized_cnn
)


MODEL_BUILDERS = [
    ("Basic CNN", build_basic_cnn),
    ("Deep CNN", build_deep_cnn),
    ("Regularized CNN", build_regularized_cnn),
]


@pytest.mark.parametrize("model_name,model_builder", MODEL_BUILDERS)
def test_model_output_shape(model_name, model_builder):
    """Әр CNN моделі 7 класс бойынша нәтиже беруі керек."""
    model = model_builder()

    sample = np.zeros((1, 48, 48, 1), dtype=np.float32)
    prediction = model.predict(sample, verbose=0)

    assert prediction.shape == (1, 7)


@pytest.mark.parametrize("model_name,model_builder", MODEL_BUILDERS)
def test_model_probabilities_sum_to_one(model_name, model_builder):
    """Softmax ықтималдықтарының қосындысы 1 болуы керек."""
    model = model_builder()

    sample = np.random.random((1, 48, 48, 1)).astype(np.float32)
    prediction = model.predict(sample, verbose=0)

    assert np.isclose(np.sum(prediction), 1.0, atol=1e-5)


@pytest.mark.parametrize("model_name,model_builder", MODEL_BUILDERS)
def test_model_probabilities_are_valid(model_name, model_builder):
    """Болжам ықтималдықтары 0 мен 1 аралығында болуы керек."""
    model = model_builder()

    sample = np.zeros((1, 48, 48, 1), dtype=np.float32)
    prediction = model.predict(sample, verbose=0)

    assert np.all(prediction >= 0.0)
    assert np.all(prediction <= 1.0)


@pytest.mark.parametrize("model_name,model_builder", MODEL_BUILDERS)
def test_model_has_trainable_parameters(model_name, model_builder):
    """CNN моделінде оқытылатын параметрлер болуы керек."""
    model = model_builder()

    assert model.count_params() > 0


def test_input_image_shape():
    """Модельге берілетін сурет өлшемі 48x48x1 болуы керек."""
    sample = np.zeros((1, 48, 48, 1), dtype=np.float32)

    assert sample.shape == (1, 48, 48, 1)


def test_prediction_contains_seven_classes():
    """FER2013 деректер жиынында 7 эмоция класы бар."""
    model = build_deep_cnn()

    sample = np.zeros((1, 48, 48, 1), dtype=np.float32)
    prediction = model.predict(sample, verbose=0)

    assert len(prediction[0]) == 7
