// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use aes::cipher::block_padding::Pkcs7;
use aes::cipher::{BlockDecryptMut, KeyIvInit};
use hmac::{Hmac, Mac};
use rsa::pkcs8::DecodePrivateKey;
use sha2::Sha512;

use crate::speke::{base64_text, cpix_children, is_element, CPIX_NAMESPACE, PSKC_NAMESPACE};
use crate::textencoding::{base64_encode, pem_block};

const XMLDSIG_NAMESPACE: &str = "http://www.w3.org/2000/09/xmldsig#";
const XMLENC_NAMESPACE: &str = "http://www.w3.org/2001/04/xmlenc#";
// CPIX 2.3 6.1.4 makes these the only algorithms
const CONTENT_KEY_CIPHER: &str = "http://www.w3.org/2001/04/xmlenc#aes256-cbc";
const DOCUMENT_KEY_CIPHER: &str = "http://www.w3.org/2001/04/xmlenc#rsa-oaep-mgf1p";
const VALUE_MAC: &str = "http://www.w3.org/2001/04/xmldsig-more#hmac-sha512";
const AES_BLOCK: usize = 16;

// the encryptor's certificate, which a key server encrypts content keys for, and its private key
pub(crate) struct DeliveryKey {
    certificate: Vec<u8>,
    private_key: rsa::PrivateKey,
}

impl core::fmt::Debug for DeliveryKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeliveryKey").finish_non_exhaustive()
    }
}

impl DeliveryKey {
    pub(crate) fn from_pem(pem: &str) -> Option<Self> {
        let private_key = pem_block(pem, "PRIVATE KEY")?;
        Some(Self {
            certificate: pem_block(pem, "CERTIFICATE")?,
            private_key: rsa::PrivateKey::from_pkcs8_der(&private_key).ok()?,
        })
    }

    pub(crate) fn delivery_data_list(&self) -> String {
        format!(
            r#"<cpix:DeliveryDataList><cpix:DeliveryData id="g2g"><cpix:DeliveryKey><ds:X509Data xmlns:ds="{XMLDSIG_NAMESPACE}"><ds:X509Certificate>{}</ds:X509Certificate></ds:X509Data></cpix:DeliveryKey></cpix:DeliveryData></cpix:DeliveryDataList>"#,
            base64_encode(&self.certificate)
        )
    }

    // the keys of the DeliveryData the response addresses to this certificate
    pub(crate) fn document_keys(
        &self,
        cpix: roxmltree::Node<'_, '_>,
    ) -> Result<DocumentKeys, &'static str> {
        let delivery_data = cpix_children(cpix, "DeliveryDataList")
            .flat_map(|list| cpix_children(list, "DeliveryData"))
            .find(|delivery_data| {
                descendant(*delivery_data, XMLDSIG_NAMESPACE, "X509Certificate")
                    .and_then(base64_text)
                    .is_some_and(|certificate| certificate == self.certificate)
            })
            .ok_or("the response has no DeliveryData for the certificate sent")?;
        let document_key = child_with_algorithm(delivery_data, "DocumentKey", CONTENT_KEY_CIPHER)?;
        let mac_method = child_with_algorithm(delivery_data, "MACMethod", VALUE_MAC)?;
        let keys = DocumentKeys {
            document_key: self
                .unwrap_key(document_key)?
                .try_into()
                .map_err(|_| "the document key is not 32 bytes")?,
            mac_key: self.unwrap_key(mac_method)?,
        };
        Ok(keys)
    }

    fn unwrap_key(&self, wrapped: roxmltree::Node<'_, '_>) -> Result<Vec<u8>, &'static str> {
        let cipher_value = encrypted_value(wrapped, DOCUMENT_KEY_CIPHER)?;
        self.private_key
            .decrypt(rsa::Oaep::<rsa_oaep_sha1::Sha1>::new(), &cipher_value)
            .map_err(|_| "the private key does not decrypt a delivered key")
    }
}

pub(crate) struct DocumentKeys {
    document_key: [u8; 32],
    mac_key: Vec<u8>,
}

impl DocumentKeys {
    // CPIX 2.3 6.1.2: the MAC covers the IV and the encrypted key, and is checked before decrypting
    pub(crate) fn content_key(
        &self,
        content_key: roxmltree::Node<'_, '_>,
    ) -> Result<Vec<u8>, &'static str> {
        let cipher_value = encrypted_value(content_key, CONTENT_KEY_CIPHER)?;
        let value_mac = descendant(content_key, PSKC_NAMESPACE, "ValueMAC")
            .and_then(base64_text)
            .ok_or("an encrypted content key has no pskc:ValueMAC")?;
        let mut mac =
            Hmac::<Sha512>::new_from_slice(&self.mac_key).expect("HMAC takes a key of any length");
        mac.update(&cipher_value);
        mac.verify_slice(&value_mac)
            .map_err(|_| "a content key's MAC does not match")?;
        let (iv, encrypted_key) = cipher_value
            .split_first_chunk::<AES_BLOCK>()
            .ok_or("an encrypted content key is shorter than its IV")?;
        let mut padded_key = encrypted_key.to_vec();
        cbc::Decryptor::<aes::Aes256>::new(&self.document_key.into(), iv.into())
            .decrypt_padded_mut::<Pkcs7>(&mut padded_key)
            .map(<[u8]>::to_vec)
            .map_err(|_| "an encrypted content key has bad padding")
    }
}

fn descendant<'a, 'input>(
    node: roxmltree::Node<'a, 'input>,
    namespace: &str,
    name: &str,
) -> Option<roxmltree::Node<'a, 'input>> {
    node.descendants()
        .find(|node| is_element(node, namespace, name))
}

fn child_with_algorithm<'a, 'input>(
    delivery_data: roxmltree::Node<'a, 'input>,
    name: &str,
    algorithm: &str,
) -> Result<roxmltree::Node<'a, 'input>, &'static str> {
    delivery_data
        .children()
        .find(|child| is_element(child, CPIX_NAMESPACE, name))
        .filter(|child| child.attribute("Algorithm") == Some(algorithm))
        .ok_or("the DeliveryData lacks a DocumentKey or MACMethod with CPIX's algorithm")
}

fn encrypted_value(key: roxmltree::Node<'_, '_>, algorithm: &str) -> Result<Vec<u8>, &'static str> {
    let method = descendant(key, XMLENC_NAMESPACE, "EncryptionMethod")
        .and_then(|method| method.attribute("Algorithm"));
    if method != Some(algorithm) {
        return Err("a key is not encrypted with CPIX's algorithm");
    }
    descendant(key, XMLENC_NAMESPACE, "CipherValue")
        .and_then(base64_text)
        .ok_or("an encrypted key has no base64 enc:CipherValue")
}
