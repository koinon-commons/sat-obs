"""Exception types of satobs.io (design phase-02 section 2.1): hierarchy and base classes. No reference key."""

import pytest

from satobs.io import errors

pytestmark = pytest.mark.unit

_PRODUCT_ERRORS = (
    errors.UnsupportedProductVersion,
    errors.SpecViolation,
    errors.ReferenceDefinitionError,
    errors.GridMismatch,
)


def test_product_error_is_value_error():
    """ProductError is the common base of reader failures and is a ValueError (design 2.1)."""
    assert issubclass(errors.ProductError, ValueError)


@pytest.mark.parametrize("cls", _PRODUCT_ERRORS)
def test_reader_failures_derive_from_product_error(cls):
    """Each reader failure type derives from ProductError (design 2.1)."""
    assert issubclass(cls, errors.ProductError)


def test_network_not_allowed_is_runtime_error():
    """NetworkNotAllowed is a RuntimeError, not a ProductError (design 2.1)."""
    assert issubclass(errors.NetworkNotAllowed, RuntimeError)
    assert not issubclass(errors.NetworkNotAllowed, errors.ProductError)


def test_missing_optional_dependency_is_import_error():
    """MissingOptionalDependency is an ImportError (design 2.1)."""
    assert issubclass(errors.MissingOptionalDependency, ImportError)


def test_siblings_are_not_subclasses_of_each_other():
    """A SpecViolation is a ProductError but not a GridMismatch (design 2.1)."""
    assert not issubclass(errors.SpecViolation, errors.GridMismatch)
    assert not issubclass(errors.GridMismatch, errors.SpecViolation)
    with pytest.raises(errors.ProductError):
        raise errors.SpecViolation("unit")


def test_all_lists_every_public_type():
    """``__all__`` names exactly the seven design types."""
    assert set(errors.__all__) == {
        "GridMismatch",
        "MissingOptionalDependency",
        "NetworkNotAllowed",
        "ProductError",
        "ReferenceDefinitionError",
        "SpecViolation",
        "UnsupportedProductVersion",
    }
