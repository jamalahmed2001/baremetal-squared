//! Remember backing ownership without keeping buffers alive between ready submissions.

use crate::backend::PinPoolBacking;
use crate::metal::Buffer;
use objc2::rc::{Retained, Weak};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLResource};
use std::collections::HashMap;
use std::sync::Arc;

type MetalBuffer = ProtocolObject<dyn MTLBuffer>;

pub(crate) fn allocation_id(buffer: &MetalBuffer) -> usize {
    let resource = ProtocolObject::<dyn MTLResource>::from_ref(buffer);
    std::ptr::from_ref(resource) as usize
}

/// Retain the allocation and, for a native pool, independently retain its external mapping.
pub(super) struct Lease {
    pub(super) buffer: Retained<MetalBuffer>,
    _pool: Option<Arc<()>>,
}

struct Backing {
    buffer: Weak<MetalBuffer>,
    pin_pool: Option<PinPoolBacking>,
}

#[derive(Default)]
pub(crate) struct Leases {
    known: HashMap<usize, Backing>,
    sweep_at: usize,
}

impl Leases {
    pub(crate) fn remember(&mut self, buffer: &Buffer) {
        self.insert(buffer, None);
    }

    pub(crate) fn remember_pool(&mut self, buffer: &Buffer, pin_pool: PinPoolBacking) {
        self.insert(buffer, Some(pin_pool));
    }

    fn insert(&mut self, buffer: &Buffer, pin_pool: Option<PinPoolBacking>) {
        if self.known.len() >= self.sweep_at {
            self.known
                .retain(|_, backing| backing.buffer.load().is_some());
            self.sweep_at = self.known.len().saturating_mul(2).max(1024);
        }
        self.known.insert(
            allocation_id(&buffer.buf),
            Backing {
                buffer: Weak::from_retained(&buffer.buf),
                pin_pool,
            },
        );
    }

    pub(crate) fn retain(&self, allocation: usize) -> Option<Lease> {
        let backing = self.known.get(&allocation)?;
        let buffer = backing.buffer.load()?;
        let pool = match &backing.pin_pool {
            Some(pin) => Some(pin()?),
            None => None,
        };
        Some(Lease {
            buffer,
            _pool: pool,
        })
    }
}
