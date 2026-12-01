//! A hook that fires once between a filter being planned and being executed.

use std::cell::RefCell;

type Hook = Box<dyn FnOnce()>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

pub(super) fn set_between_plan_and_exec(hook: impl FnOnce() + 'static) {
    HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
}

pub(super) fn is_pending() -> bool {
    HOOK.with(|h| h.borrow().is_some())
}

pub(super) fn run_between_plan_and_exec() {
    if let Some(hook) = HOOK.with(|h| h.borrow_mut().take()) {
        hook();
    }
}
