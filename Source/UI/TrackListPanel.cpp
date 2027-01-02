#include "TrackListPanel.h"
#include "Accessibility/ScreenReaderAnnouncer.h"
#include "Components/AppFont.h"
#include "Components/DarkLookAndFeel.h"
#include "../Utils/Localization.h"
#include "../Utils/UI/Theme.h"
#include "BinaryData.h"

namespace
{
constexpr float rowCorner = 6.0f;
constexpr float borderThickness = 1.5f;
constexpr int textInsetX = 32; // right of the tick
constexpr float inactiveBorderAlpha = 0.3f;

const juce::Colour activeFill{0xFF353535u};
const juce::Colour inactiveText{0xFF9A9A9Au};

// The tick at the left of a row: this track is edited with the active one.
class Tick final : public juce::ToggleButton
{
public:
    void paintButton(juce::Graphics& g, bool over, bool) override
    {
        const auto box = getLocalBounds().toFloat().withSizeKeepingCentre(13.0f, 13.0f);
        const bool on = getToggleState();
        if (on)
        {
            g.setColour(APP_COLOR_PRIMARY.withAlpha(isEnabled() ? 1.0f : 0.55f));
            g.fillRoundedRectangle(box, 3.0f);
            juce::Path mark;
            mark.startNewSubPath(box.getX() + 3.0f, box.getCentreY());
            mark.lineTo(box.getX() + 5.5f, box.getBottom() - 3.5f);
            mark.lineTo(box.getRight() - 3.0f, box.getY() + 3.5f);
            g.setColour(juce::Colours::white);
            g.strokePath(mark, juce::PathStrokeType(1.6f));
        }
        else
        {
            g.setColour(juce::Colours::white.withAlpha(over ? 0.7f : 0.35f));
            g.drawRoundedRectangle(box.reduced(0.5f), 3.0f, 1.0f);
        }
    }
};
} // namespace

TrackListPanel::TrackListPanel()
{
    setOpaque(false);
    setTitle(TR("panel.tracks"));
    setWantsKeyboardFocus(true);
    setMouseClickGrabsKeyboardFocus(false);

    pinImage = juce::ImageFileFormat::loadFrom(BinaryData::pin_png,
                                               static_cast<size_t>(BinaryData::pin_pngSize));

    // The label is painted by the panel so it can wrap in the narrow panel;
    // the toggle only draws the switch.
    useDawColourToggle.setClickingTogglesState(true);
    useDawColourToggle.setToggleState(useDawTrackColour, juce::dontSendNotification);
    useDawColourToggle.addListener(this);
    addAndMakeVisible(useDawColourToggle);
    followToggle.setClickingTogglesState(true);
    followToggle.addListener(this);
    addChildComponent(followToggle);
    matchButton.setLookAndFeel(&DarkLookAndFeel::getInstance());
    matchButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF3E3E3Eu));
    matchButton.setColour(juce::TextButton::textColourOffId, APP_COLOR_TEXT_PRIMARY);
    matchButton.setMouseClickGrabsKeyboardFocus(false);
    matchButton.onClick = [this] { if (onMatchToLead) onMatchToLead(); };
    addChildComponent(matchButton);
    refreshLocalisedText();
}

void TrackListPanel::refreshLocalisedText()
{
    setTitle(TR("panel.tracks"));
    useDawColourToggle.setTitle(TR("panel.use_daw_track_color"));
    followToggle.setTitle(TR("tracks.others_follow"));
    followToggle.setTooltip(TR("tracks.others_follow_tip"));
    matchButton.setButtonText(TR("tracks.match_to_lead"));
    matchButton.setTooltip(TR("tracks.match_to_lead_tip"));
    for (size_t i = 0; i < ticks.size() && i < tracks.size(); ++i)
    {
        ticks[i]->setTitle(TR("tracks.edit_together") + ": " + tracks[i].name);
        ticks[i]->setTooltip(TR("tracks.edit_together"));
    }
    for (size_t i = 0; i < pinButtons.size(); ++i)
    {
        const auto name = (i < tracks.size()) ? tracks[i].name : juce::String();
        pinButtons[i]->setTitle(name.isNotEmpty()
                                    ? (TR("tooltip.reference_track") + ": " + name)
                                    : TR("tooltip.reference_track"));
        pinButtons[i]->setTooltip(TR("tooltip.reference_track"));
    }
    repaint();
}

std::unique_ptr<juce::AccessibilityHandler> TrackListPanel::createAccessibilityHandler()
{
    class TrackListHandler final : public juce::AccessibilityHandler
    {
    public:
        explicit TrackListHandler(TrackListPanel& p)
            : juce::AccessibilityHandler(p, juce::AccessibilityRole::list), panel(p)
        {
        }

        juce::String getTitle() const override
        {
            juce::String title = TR("panel.tracks");
            if (panel.tracks.empty())
                return title;

            int idx = panel.focusedTrackIndex;
            if (idx < 0 || idx >= static_cast<int>(panel.tracks.size()))
            {
                for (size_t i = 0; i < panel.tracks.size(); ++i)
                {
                    if (panel.tracks[i].key == panel.activeKey)
                    {
                        idx = static_cast<int>(i);
                        break;
                    }
                }
            }
            if (idx < 0 || idx >= static_cast<int>(panel.tracks.size()))
                idx = 0;

            const auto& t = panel.tracks[static_cast<size_t>(idx)];
            title += ", " + t.name;
            if (t.key == panel.activeKey)
                title += ", " + TR("a11y.active");
            else if (t.pinned)
                title += ", " + TR("tooltip.reference_track");
            return title;
        }

    private:
        TrackListPanel& panel;
    };

    return std::make_unique<TrackListHandler>(*this);
}

bool TrackListPanel::keyPressed(const juce::KeyPress& key)
{
    if (!AccessibilityUI::ScreenReaderAnnouncer::isScreenReaderActive() ||
        tracks.empty() || key.getModifiers().isAnyModifierKeyDown())
        return false;

    auto resolveFocusedIndex = [this]() -> int
    {
        if (focusedTrackIndex >= 0 && focusedTrackIndex < static_cast<int>(tracks.size()))
            return focusedTrackIndex;
        for (size_t i = 0; i < tracks.size(); ++i)
            if (tracks[i].key == activeKey)
                return static_cast<int>(i);
        return 0;
    };

    const int code = key.getKeyCode();
    if (code == juce::KeyPress::upKey || code == juce::KeyPress::downKey)
    {
        const int dir = (code == juce::KeyPress::downKey) ? 1 : -1;
        const int cur = resolveFocusedIndex();
        const int next = juce::jlimit(0, static_cast<int>(tracks.size()) - 1, cur + dir);
        if (next == focusedTrackIndex)
            return true;
        focusedTrackIndex = next;
        const auto& tr = tracks[static_cast<size_t>(next)];
        juce::String msg = tr.name;
        if (tr.key == activeKey)
            msg += ", " + TR("a11y.active");
        else if (tr.pinned)
            msg += ", " + TR("tooltip.reference_track");
        AccessibilityUI::ScreenReaderAnnouncer::announce(*this, msg);
        repaint();
        return true;
    }

    if (code == juce::KeyPress::returnKey || code == juce::KeyPress::spaceKey)
    {
        const int idx = resolveFocusedIndex();
        focusedTrackIndex = idx;
        const auto& tr = tracks[static_cast<size_t>(idx)];
        if (tr.key != activeKey && onTrackSelected)
        {
            const juce::String name = tr.name;
            onTrackSelected(tr.key);
            AccessibilityUI::ScreenReaderAnnouncer::announce(
                *this, name + ", " + TR("a11y.active"));
        }
        return true;
    }

    if (key.getTextCharacter() == 'p' || key.getTextCharacter() == 'P')
    {
        const int idx = resolveFocusedIndex();
        focusedTrackIndex = idx;
        if (idx >= 0 && idx < static_cast<int>(pinButtons.size()))
        {
            auto& btn = pinButtons[static_cast<size_t>(idx)];
            if (btn->isEnabled())
            {
                // Toggle synchronously: JUCE's triggerClick() defers toggling (~150 ms),
                // so reading getToggleState() right after it returned the stale state.
                const bool nextPinned = !btn->getToggleState();
                const juce::String trackKey = tracks[static_cast<size_t>(idx)].key;
                const juce::String trackName = tracks[static_cast<size_t>(idx)].name;
                btn->setToggleState(nextPinned, juce::dontSendNotification);
                tracks[static_cast<size_t>(idx)].pinned = nextPinned;
                if (onTrackPinChanged)
                    onTrackPinChanged(trackKey, nextPinned);
                const juce::String msg = trackName + (nextPinned
                                                          ? (", " + TR("tooltip.reference_track"))
                                                          : "");
                AccessibilityUI::ScreenReaderAnnouncer::announce(*this, msg);
                repaint();
            }
            return true;
        }
    }

    return false;
}

void TrackListPanel::setChordTracks(bool chords)
{
    if (chordTracks == chords)
        return;
    const int height = getPreferredHeight();
    chordTracks = chords;
    updatePinButtons();
    if (getPreferredHeight() != height)
    {
        resized();
        if (onPreferredHeightChanged)
            onPreferredHeightChanged();
    }
    repaint();
}

void TrackListPanel::setUseDawTrackColour(bool use)
{
    useDawTrackColour = use;
    useDawColourToggle.setToggleState(use, juce::dontSendNotification);
    repaint();
}

void TrackListPanel::buttonClicked(juce::Button* button)
{
    if (button == &followToggle && onOthersFollowChanged)
        onOthersFollowChanged(followToggle.getToggleState());
    if (button != &useDawColourToggle)
        return;

    useDawTrackColour = useDawColourToggle.getToggleState();
    repaint();
    if (onUseDawTrackColourChanged)
        onUseDawTrackColourChanged(useDawTrackColour);
}

juce::Colour TrackListPanel::colourFor(const MainViewTrackEntry& track) const
{
    return resolveTrackColour(track, useDawTrackColour);
}

void TrackListPanel::rebuildPinButtons()
{
    for (auto& button : pinButtons)
        removeChildComponent(button.get());
    pinButtons.clear();
    for (auto& tick : ticks)
        removeChildComponent(tick.get());
    ticks.clear();

    for (size_t i = 0; i < tracks.size(); ++i)
    {
        auto button = std::make_unique<ToggleButton>();
        button->setImage(pinImage);
        button->setTitle(TR("tooltip.reference_track") + ": " + tracks[i].name);
        button->setTooltip(TR("tooltip.reference_track"));
        button->setClickingTogglesState(true);
        button->onClick = [this, i]
        {
            if (i >= tracks.size() || i >= pinButtons.size())
                return;
            const auto& track = tracks[i];
            if (track.key == activeKey)
                return;
            const bool pinned = pinButtons[i]->getToggleState();
            tracks[i].pinned = pinned; // the editor republishes to confirm
            if (onTrackPinChanged)
                onTrackPinChanged(track.key, pinned);
        };
        addAndMakeVisible(*button);
        pinButtons.push_back(std::move(button));

        auto tick = std::make_unique<Tick>();
        tick->setTitle(TR("tracks.edit_together") + ": " + tracks[i].name);
        tick->setTooltip(TR("tracks.edit_together"));
        tick->setMouseClickGrabsKeyboardFocus(false);
        tick->onClick = [this, i]
        {
            if (i < tracks.size() && i < ticks.size() && tracks[i].key != activeKey && onTrackJoinChanged)
                onTrackJoinChanged(tracks[i].key, ticks[i]->getToggleState());
        };
        addAndMakeVisible(*tick);
        ticks.push_back(std::move(tick));
    }
}

void TrackListPanel::updatePinButtons()
{
    for (size_t i = 0; i < pinButtons.size() && i < tracks.size(); ++i)
    {
        const bool isActive = tracks[i].key == activeKey;
        // Always off and disabled on the active track.
        pinButtons[i]->setEnabled(!isActive);
        pinButtons[i]->setToggleState(!isActive && tracks[i].pinned,
                                      juce::dontSendNotification);
        // The active track is always part of the edit.
        ticks[i]->setEnabled(!isActive);
        ticks[i]->setToggleState(isActive || tracks[i].joined, juce::dontSendNotification);
        ticks[i]->setVisible(tracks.size() > 1);
    }
    followToggle.setVisible(showsPartTools());
    matchButton.setVisible(showsPartTools());
}

void TrackListPanel::layoutPinButtons()
{
    for (size_t i = 0; i < pinButtons.size(); ++i)
    {
        const int rowY = static_cast<int>(i) * (rowHeight + rowGap);
        pinButtons[i]->setBounds(getWidth() - pinRightInset - pinButtonWidth,
                                 rowY + (rowHeight - pinButtonHeight) / 2,
                                 pinButtonWidth, pinButtonHeight);
        ticks[i]->setBounds(7, rowY, tickWidth, rowHeight);
    }
}

int TrackListPanel::rowsHeight() const
{
    // Room for the "no tracks" line when empty.
    if (tracks.empty())
        return rowHeight;

    const int n = static_cast<int>(tracks.size());
    return n * rowHeight + (n - 1) * rowGap;
}

bool TrackListPanel::anyJoined() const
{
    for (const auto& track : tracks)
        if (track.joined && track.key != activeKey)
            return true;
    return false;
}

int TrackListPanel::togetherHeight() const
{
    return showsPartTools() ? switchRowHeight + switchGap + matchButtonHeight + switchGap : 0;
}

juce::Rectangle<int> TrackListPanel::followLabelBounds() const
{
    return showsPartTools() ? juce::Rectangle<int>(0, rowsHeight() + switchGap, getWidth(), switchRowHeight).withTrimmedLeft(switchLabelX)
                            : juce::Rectangle<int>();
}

juce::Rectangle<int> TrackListPanel::switchRowBounds() const
{
    return {0, rowsHeight() + switchGap + togetherHeight(), getWidth(), switchRowHeight};
}

juce::Rectangle<int> TrackListPanel::switchLabelBounds() const
{
    return switchRowBounds().withTrimmedLeft(switchLabelX);
}

void TrackListPanel::resized()
{
    const auto row = switchRowBounds();
    // Nudged 3px left of the content edge; the switch is drawn 4px inside
    // the toggle's bounds, so nothing is clipped.
    layoutPinButtons();
    useDawColourToggle.setBounds(row.withWidth(switchWidth)
                                     .withSizeKeepingCentre(switchWidth, 24)
                                     .translated(-3, 0));
    followToggle.setBounds(juce::Rectangle<int>(0, rowsHeight() + switchGap, switchWidth, switchRowHeight)
                               .withSizeKeepingCentre(switchWidth, 24)
                               .translated(-3, 0));
    matchButton.setBounds(0, rowsHeight() + 2 * switchGap + switchRowHeight, getWidth(), matchButtonHeight);
}

int TrackListPanel::rowAt(juce::Point<int> position) const
{
    if (position.x < 0 || position.x >= getWidth() || position.y < 0)
        return -1;

    const int stride = rowHeight + rowGap;
    const int index = position.y / stride;
    if (index >= static_cast<int>(tracks.size()) || position.y % stride >= rowHeight)
        return -1;

    return index;
}

void TrackListPanel::mouseMove(const juce::MouseEvent& e)
{
    const int index = rowAt(e.getPosition());
    const bool clickable = (index >= 0 && tracks[static_cast<size_t>(index)].key != activeKey)
                           || switchLabelBounds().contains(e.getPosition())
                           || followLabelBounds().contains(e.getPosition());
    setMouseCursor(clickable ? juce::MouseCursor::PointingHandCursor
                             : juce::MouseCursor::NormalCursor);
}

void TrackListPanel::mouseExit(const juce::MouseEvent&)
{
    setMouseCursor(juce::MouseCursor::NormalCursor);
}

void TrackListPanel::mouseDown(const juce::MouseEvent& e)
{
    pressedRow = e.mods.isPopupMenu()                              ? -1
                 : switchLabelBounds().contains(e.getPosition())   ? -2
                 : followLabelBounds().contains(e.getPosition())   ? -3
                                                                   : rowAt(e.getPosition());
}

void TrackListPanel::mouseUp(const juce::MouseEvent& e)
{
    // Pressed and let go on the same thing, however long it was held and if
    // the mouse slipped a little.
    const int pressed = std::exchange(pressedRow, -1);

    // The label toggles the switch too.
    if (pressed == -2 && switchLabelBounds().contains(e.getPosition()))
    {
        useDawColourToggle.triggerClick();
        return;
    }

    if (pressed == -3 && followLabelBounds().contains(e.getPosition()))
    {
        followToggle.triggerClick();
        return;
    }

    const int index = rowAt(e.getPosition());
    if (index < 0 || index != pressed)
        return;

    const auto key = tracks[static_cast<size_t>(index)].key;
    if (key == activeKey)
        return;

    // The editor confirms by republishing the list with this track active.
    if (onTrackSelected)
        onTrackSelected(key);
}

void TrackListPanel::setTracks(const std::vector<MainViewTrackEntry>& newTracks,
                               const juce::String& newActiveKey)
{
    const int height = getPreferredHeight();
    const bool rowsChanged = newTracks.size() != tracks.size();
    tracks = newTracks;
    activeKey = newActiveKey;

    if (rowsChanged)
        rebuildPinButtons();
    updatePinButtons();

    if (rowsChanged || getPreferredHeight() != height)
    {
        resized(); // the switch sits below the rows
        if (onPreferredHeightChanged)
            onPreferredHeightChanged();
    }

    repaint();
}

int TrackListPanel::getPreferredHeight() const
{
    return rowsHeight() + switchGap + togetherHeight() + switchRowHeight;
}

void TrackListPanel::paint(juce::Graphics& g)
{
    // Switch label, wrapped to two lines if the panel is too narrow for one.
    // Same 14px as the switch labels DarkLookAndFeel draws in the right panel.
    g.setFont(AppFont::getFont(14.0f));
    g.setColour(APP_COLOR_TEXT_PRIMARY);
    g.drawFittedText(TR("panel.use_daw_track_color"), switchLabelBounds(),
                     juce::Justification::centredLeft, 2, 1.0f);
    if (showsPartTools())
        g.drawFittedText(TR("tracks.others_follow"), followLabelBounds(), juce::Justification::centredLeft, 2, 1.0f);

    const auto font = AppFont::getFont(13.0f);
    g.setFont(font);

    if (tracks.empty())
    {
        g.setColour(APP_COLOR_TEXT_MUTED);
        g.drawText(TR("panel.no_tracks"),
                   juce::Rectangle<int>(0, 0, getWidth(), rowHeight).withTrimmedLeft(textInsetX),
                   juce::Justification::centredLeft, true);
        return;
    }

    int y = 0;
    for (const auto& track : tracks)
    {
        const bool isActive = track.key == activeKey;
        const auto colour = colourFor(track);
        const auto row = juce::Rectangle<int>(0, y, getWidth(), rowHeight);
        const auto rowF = row.toFloat().reduced(borderThickness * 0.5f);

        if (isActive)
        {
            g.setColour(activeFill);
            g.fillRoundedRectangle(rowF, rowCorner);
        }

        g.setColour(isActive ? colour : colour.withAlpha(inactiveBorderAlpha));
        g.drawRoundedRectangle(rowF, rowCorner, borderThickness);

        g.setColour(isActive ? colour : inactiveText);
        // Leave room for the pin button on the right.
        g.drawText(track.name,
                   row.withTrimmedLeft(tracks.size() > 1 ? textInsetX : 15)
                       .withTrimmedRight(pinRightInset + pinButtonWidth + 4),
                   juce::Justification::centredLeft, true);

        y += rowHeight + rowGap;
    }
}
