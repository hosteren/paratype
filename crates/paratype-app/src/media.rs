//! Pauses music and video while someone dictates, and continues it afterwards.
//!
//! Also needed when nobody asked for a pause: a Bluetooth headset has to leave music
//! mode to use its microphone, its output disappears for a moment, and the sound system
//! then pauses every player that used it, for good.

use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use gtk4::gio::prelude::*;
use gtk4::gio::{self, DBusCallFlags, DBusConnection};
use gtk4::glib::{self, Variant, VariantTy};
use paratype_audio::{default_sink, sink_exists};

const PLAYER: &str = "org.mpris.MediaPlayer2.Player";

enum Ask {
    Hush {
        pause: bool,
        headset: bool,
        done: Sender<()>,
    },
    Resume,
    /// Like `Resume`, for when Paratype closes: no waiting for the headset.
    Finish(Sender<()>),
}

/// One thread owns the list of paused players, so quick dictations cannot confuse it.
pub(crate) struct Media(Sender<Ask>);

impl Media {
    pub(crate) fn new() -> Self {
        let (tx, rx) = channel();
        thread::spawn(move || {
            match gio::bus_get_sync(gio::BusType::Session, None::<&gio::Cancellable>) {
                Ok(bus) => run(&bus, &rx),
                Err(err) => eprintln!("[paratype] cannot reach media players: {err}"),
            }
        });
        Self(tx)
    }

    /// Remembers what is playing and, with `pause`, pauses it. A headset that has to
    /// switch must wait for the receiver first.
    pub(crate) fn hush(&self, pause: bool, headset: bool) -> Receiver<()> {
        let (done, wait) = channel();
        if pause || headset {
            let _ = self.0.send(Ask::Hush {
                pause,
                headset,
                done,
            });
        }
        wait
    }

    pub(crate) fn resume(&self) {
        let _ = self.0.send(Ask::Resume);
    }

    pub(crate) fn finish(&self) {
        let (done, wait) = channel();
        let _ = self.0.send(Ask::Finish(done));
        let _ = wait.recv_timeout(Duration::from_secs(1));
    }
}

fn run(bus: &DBusConnection, asks: &Receiver<Ask>) {
    let mut held: Vec<String> = Vec::new();
    let mut output: Option<String> = None;
    let mut next = asks.recv().ok();
    while let Some(ask) = next.take() {
        match ask {
            Ask::Hush {
                pause,
                headset,
                done,
            } => {
                if headset && output.is_none() {
                    output = default_sink();
                }
                for player in playing(bus) {
                    if pause {
                        call(bus, &player, "Pause");
                    }
                    if !held.contains(&player) {
                        held.push(player);
                    }
                }
                let _ = done.send(());
            }
            Ask::Resume => {
                if !held.is_empty() {
                    // Playing into a missing headset would come out of the speakers.
                    if let Some(sink) = &output {
                        match wait_for(sink, asks) {
                            Ok(()) => {}
                            // Somebody is dictating again: keep holding.
                            Err(Some(ask)) => {
                                next = Some(ask);
                                continue;
                            }
                            Err(None) => return,
                        }
                    }
                    let started = play(bus, &held);
                    if started > 0 {
                        eprintln!("[paratype] continued {started} media player(s)");
                        // The sound system may have been late with its own pause.
                        thread::sleep(Duration::from_millis(600));
                        play(bus, &held);
                    }
                    held.clear();
                }
                output = None;
            }
            Ask::Finish(done) => {
                play(bus, &held);
                held.clear();
                let _ = done.send(());
            }
        }
        if next.is_none() {
            next = asks.recv().ok();
        }
    }
}

/// Waits until the headset plays music again, at most four seconds. An `Err` holds the
/// request that came in between, or nothing when the app is closing.
fn wait_for(sink: &str, asks: &Receiver<Ask>) -> Result<(), Option<Ask>> {
    let started = Instant::now();
    let mut seen = 0;
    while seen < 2 && started.elapsed() < Duration::from_secs(4) {
        match asks.recv_timeout(Duration::from_millis(250)) {
            Ok(ask) => return Err(Some(ask)),
            Err(RecvTimeoutError::Disconnected) => return Err(None),
            Err(RecvTimeoutError::Timeout) => {}
        }
        seen = if sink_exists(sink) { seen + 1 } else { 0 };
    }
    Ok(())
}

/// Continues the held players that are still paused. Nothing, if something else has
/// been started meanwhile.
fn play(bus: &DBusConnection, held: &[String]) -> usize {
    if playing(bus).iter().any(|p| !held.contains(p)) {
        return 0;
    }
    let paused = held.iter().filter(|p| is(bus, p, "Paused"));
    paused.filter(|p| call(bus, p, "Play")).count()
}

fn playing(bus: &DBusConnection) -> Vec<String> {
    let reply = bus.call_sync(
        Some("org.freedesktop.DBus"),
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "ListNames",
        None,
        None::<&VariantTy>,
        DBusCallFlags::NONE,
        500,
        None::<&gio::Cancellable>,
    );
    let names: Vec<String> = reply
        .ok()
        .and_then(|r| r.child_value(0).get())
        .unwrap_or_default();
    names
        .into_iter()
        .filter(|n| n.starts_with("org.mpris.MediaPlayer2."))
        // A phone's music, and a stand-in for players that are already listed.
        .filter(|n| !n.contains(".kdeconnect") && !n.ends_with(".playerctld"))
        .filter(|n| is(bus, n, "Playing"))
        .collect()
}

fn is(bus: &DBusConnection, player: &str, status: &str) -> bool {
    let reply = bus.call_sync(
        Some(player),
        "/org/mpris/MediaPlayer2",
        "org.freedesktop.DBus.Properties",
        "Get",
        Some(&(PLAYER, "PlaybackStatus").to_variant()),
        None::<&VariantTy>,
        DBusCallFlags::NO_AUTO_START,
        200,
        None::<&gio::Cancellable>,
    );
    let value = reply.ok().and_then(|r| r.child_value(0).as_variant());
    value.is_some_and(|v: Variant| v.str() == Some(status))
}

fn call(bus: &DBusConnection, player: &str, method: &str) -> bool {
    let reply: Result<Variant, glib::Error> = bus.call_sync(
        Some(player),
        "/org/mpris/MediaPlayer2",
        PLAYER,
        method,
        None,
        None::<&VariantTy>,
        DBusCallFlags::NO_AUTO_START,
        400,
        None::<&gio::Cancellable>,
    );
    reply.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn connect(address: &str) -> DBusConnection {
        let flags = gio::DBusConnectionFlags::AUTHENTICATION_CLIENT
            | gio::DBusConnectionFlags::MESSAGE_BUS_CONNECTION;
        DBusConnection::for_address_sync(address, flags, None, None::<&gio::Cancellable>).unwrap()
    }

    /// A pretend player on its own thread. Returns its status.
    fn player(address: &str, name: &str, status: &str) -> Arc<Mutex<String>> {
        let state = Arc::new(Mutex::new(status.to_string()));
        let (address, name, shared) = (address.to_string(), name.to_string(), Arc::clone(&state));
        let (ready, wait) = channel();
        thread::spawn(move || {
            let context = glib::MainContext::new();
            context
                .with_thread_default(|| {
                    let bus = connect(&address);
                    let xml = format!(
                        "<node><interface name='{PLAYER}'><method name='Play'/><method name='Pause'/>\
                         <property name='PlaybackStatus' type='s' access='read'/></interface></node>"
                    );
                    let node = gio::DBusNodeInfo::for_xml(&xml).unwrap();
                    let read = Arc::clone(&shared);
                    let _id = bus
                        .register_object(
                            "/org/mpris/MediaPlayer2",
                            &node.lookup_interface(PLAYER).unwrap(),
                        )
                        .method_call(move |_, _, _, _, method, _, call| {
                            let now = if method == "Play" { "Playing" } else { "Paused" };
                            *shared.lock().unwrap() = now.to_string();
                            call.return_value(None);
                        })
                        .property(move |_, _, _, _, _| read.lock().unwrap().to_variant())
                        .build()
                        .unwrap();
                    bus.call_sync(
                        Some("org.freedesktop.DBus"),
                        "/org/freedesktop/DBus",
                        "org.freedesktop.DBus",
                        "RequestName",
                        Some(&(name.as_str(), 0u32).to_variant()),
                        None::<&VariantTy>,
                        DBusCallFlags::NONE,
                        1000,
                        None::<&gio::Cancellable>,
                    )
                    .unwrap();
                    ready.send(()).unwrap();
                    glib::MainLoop::new(Some(&context), false).run();
                })
                .unwrap();
        });
        wait.recv().unwrap();
        state
    }

    #[test]
    fn only_what_was_playing_continues() {
        if glib::find_program_in_path("dbus-daemon").is_none() {
            return;
        }
        let daemon = gio::TestDBus::new(gio::TestDBusFlags::NONE);
        daemon.up();
        let address = daemon.bus_address().unwrap().to_string();
        let music = player(&address, "org.mpris.MediaPlayer2.music", "Playing");
        let video = player(&address, "org.mpris.MediaPlayer2.video", "Paused");
        let phone = player(&address, "org.mpris.MediaPlayer2.kdeconnect.x", "Playing");
        let now = |p: &Arc<Mutex<String>>| p.lock().unwrap().clone();

        let (tx, rx) = channel();
        let media = Media(tx);
        let bus = connect(&address);
        thread::spawn(move || run(&bus, &rx));

        media.hush(true, false).recv().unwrap();
        assert_eq!(
            [now(&music), now(&video), now(&phone)],
            ["Paused", "Paused", "Playing"]
        );
        // A second dictation before the first one's music is back.
        media.hush(true, false).recv().unwrap();
        media.finish();
        assert_eq!([now(&music), now(&video)], ["Playing", "Paused"]);

        // Without our pause, the headset's switch may still stop the music.
        media.hush(false, true).recv().unwrap();
        assert_eq!(now(&music), "Playing");
        *music.lock().unwrap() = "Paused".into();
        media.finish();
        assert_eq!(now(&music), "Playing");

        // Something new was started while dictating: leave it alone.
        media.hush(true, false).recv().unwrap();
        *video.lock().unwrap() = "Playing".into();
        media.finish();
        assert_eq!([now(&music), now(&video)], ["Paused", "Playing"]);
        daemon.down();
    }
}
