//! Help ▸ Report a Bug. A test binary of its own: the page is one switch for the whole process.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::channel;

use egui_kittest::Harness;
use filmcraft_engine::Session;
use filmcraft_ui_egui::FilmcraftApp;
use filmcraft_ui_egui::menus::{self, MenuItem};
use filmcraft_ui_egui::panels::clip_dialogs::intercept_quit;
use serde_json::json;

#[test]
fn the_menu_opens_the_page_and_no_command_of_the_menu_bar_passes_it() {
    let (menu, inbox) = channel::<String>();
    let sent: Rc<RefCell<Vec<MenuItem>>> = Rc::default();
    let sink = sent.clone();
    let mut app = FilmcraftApp::new(Session::default());
    let item = menus::menu_items(&app).into_iter().find(|it| it.id == "help.reportIssue").unwrap();
    assert_eq!((item.label.as_str(), item.enabled, item.path.join(" ")), ("Report a Bug", true, "Help".to_string()));
    app.command_inbox = Some(inbox);
    app.hooks.menu_changed = Some(Box::new(move |items: &[MenuItem]| *sink.borrow_mut() = items.to_vec()));
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 980.0)).with_max_steps(10_000).build_eframe(move |_cc| app);
    let choose = |h: &mut Harness<'static, FilmcraftApp>, id: &str| {
        menu.send(id.into()).unwrap();
        h.run_steps(3);
    };
    let on = |id: &str| sent.borrow().iter().find(|it| it.id == id).unwrap().enabled;

    choose(&mut h, "help.reportIssue");
    assert!(craft_publik::report::is_open());
    // Cut, Copy, Paste and Select All are for the text of the page; the project's commands are grey.
    assert_eq!(["edit.cut", "edit.copy", "edit.paste", "edit.selectAll", "file.newProject"].map(on), [true, true, true, true, false]);
    let revision = h.state().session.revision;
    choose(&mut h, "file.openDemoProject");
    assert_eq!(h.state().session.revision, revision, "no command reaches the project behind the page");

    // Quit asks about unsaved work: the question takes the place of the page.
    h.state_mut().session.execute("file.newSequence", json!({"width": 16, "height": 16})).unwrap();
    assert!(intercept_quit(h.state_mut()));
    assert!(!craft_publik::report::is_open());
    h.run_steps(3);
    assert!(on("file.newProject"), "the menu bar is back");
}
