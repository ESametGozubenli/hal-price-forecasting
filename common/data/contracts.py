"""Verified schema provenance, nominal membership audits and X/y alignment."""
import re

from common.data.eligibility import observation_roles


def check_source_hashes(common_hash,counterpart_hash,expected=None):
    values = [common_hash,counterpart_hash] + ([expected] if expected is not None else [])
    if any(not isinstance(value,str) or not re.fullmatch("[0-9a-fA-F]{64}",value) for value in values):
        raise ValueError("Ortak kaynak SHA-256 kaydı eksik veya geçersiz")
    if len({value.lower() for value in values})!=1:
        raise ValueError("Burak ve Resul ortak kaynak SHA-256 uyuşmazlığı")


def validate_contract(contract,schema,expected_hash):
    if not isinstance(contract,dict) or contract.get("status")!="approved" or not contract.get("version"):
        raise PermissionError("Veri sözleşmesi onaylanmalı")
    check_source_hashes(contract.get("hal_source_sha256"),expected_hash)
    shared=contract.get("common_source_sha256")
    counterpart=contract.get("counterpart_source_sha256")
    check_source_hashes(shared,shared if schema.task=="regression" and counterpart is None else counterpart)
    if schema.resolution=="monthly" and contract.get("monthly_origin_policy")!=schema.monthly_origin_policy:
        raise PermissionError("Aylık başlangıç ve H1 sözleşmesi onaylanmalı")
    if (contract.get("eligibility_columns")!=schema.observation_columns
            or set(schema.observation_columns)!=observation_roles(schema.resolution,schema.task)
            or contract.get("membership_columns")!=schema.membership_columns
            or not schema.membership_columns):
        raise PermissionError("Onaylı gözlem ve bölüm üyeliği eşlemesi gerekli")


def require_aligned(X,y):
    if len(X)!=len(y) or not X.index.is_unique or not X.index.equals(y.index):
        raise ValueError("X ve y satırları veya sırası uyuşmuyor")
    if y.isna().any():
        raise ValueError("Eğitimde etkin NaN hedef olamaz")
