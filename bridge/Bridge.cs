using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using GameplayEntities;
using Multiplayer;
using Key = LLHandlers.InputAction;

public static class Bridge {
    static UdpClient socket;
    static ALDOKEMAOMB pilot;
    static int sequence, mask, previous, tick;
    static bool eligible;
    static readonly bool observe = Environment.GetEnvironmentVariable("ALE_OBSERVE") == "1";
    // Local four-player free-for-all where Aletheia plays every seat, J1 and the three CPUs.
    static readonly bool selfplay = !observe && Environment.GetEnvironmentVariable("ALE_SELFPLAY") == "1";
    // Without an answer for a second (20 decisions), the game gets its own controls back.
    const int PATIENCE = 20;
    static int missed = PATIENCE;
    static bool driving; // Only true inside World.FrameUpdate.
    static PlayerEntity captain;
    static readonly int[] held = new int[MAX], before = new int[MAX];
    // Header 8 bytes, 8 stage and ball floats, 20 ball bytes, then 48 bytes per player.
    // See arena.decode.
    const int HEADER = 8, GLOBALS = 8 * 4, BALL = 4 + 4 * 4, PLAYER = 4 + 6 * 4 + 4 + 4 * 4, MAX = 4;
    static readonly byte[] packet = new byte[HEADER + GLOBALS + BALL + MAX * PLAYER];
    static readonly PlayerEntity[] players = new PlayerEntity[MAX];

    static int Put(int at, params double[] values) {
        foreach (double value in values) {
            BitConverter.GetBytes((float)value).CopyTo(packet, at);
            at += 4;
        }
        return at;
    }

    // One request per decision. Never wait indefinitely for the trainer.
    static byte[] Exchange(byte kind, byte count, int length, int size) {
        try {
            if (socket == null) {
                socket = new UdpClient();
                socket.Connect(IPAddress.Loopback, observe ? 19862 : selfplay ? 19863 : 19861);
            }
            BitConverter.GetBytes(++sequence).CopyTo(packet, 0);
            packet[4] = 3; // protocol version
            packet[5] = kind;
            packet[6] = 0; // Aletheia plays index 0
            packet[7] = count;
            if (observe) {
                socket.Send(packet, length);
                return null;
            }
            IPEndPoint source = null;
            while (socket.Available>0) socket.Receive(ref source);
            socket.Send(packet, length);
            var clock = Stopwatch.StartNew();
            int wait = 8000;
            while (wait>0 && socket.Client.Poll(wait, SelectMode.SelectRead)) {
                byte[] reply = socket.Receive(ref source);
                if (reply.Length==size && BitConverter.ToInt32(reply,0)==sequence) return reply;
                if (!selfplay) break;
                // A late answer to an older frame must not hide the current one.
                wait = 8000-(int)(clock.Elapsed.TotalMilliseconds*1000);
            }
        } catch (SocketException) {}
        return null;
    }

    static double F(HHBCPNCDNDH n) { return HHBCPNCDNDH.MKPCFEPIMHG(n); }
    static double X(IBGCBLLKIHA v) { return F(v.GCPKPHMKLBN); }
    static double Y(IBGCBLLKIHA v) { return F(v.CGJJEHPPOAN); }

    // F() returns the game's fixed point divided by 1776. One is 2^32.
    static double R(HHBCPNCDNDH n) { return F(n)*1776.0/4294967296.0; }

    // Game seconds left before the hitstun ends.
    static double Stun(HitableData d) {
        return d.hitstunState==HitstunState.NONE ? 0 :
            System.Math.Max(0,R(d.hitstunDuration)-R(d.hitstunTimer));
    }

    static int Flight(int at, BallEntity ball) {
        HitableData d=ball.hitableData;
        packet[at]=(byte)ball.ballData.ballState;
        packet[at+1]=(byte)d.hitstunState;
        packet[at+2]=(byte)(d.canBeHitByPlayer ? 1 : 0);
        packet[at+3]=0;
        double pixel=R(World.FPIXEL60_SIZE);
        return Put(at+4,pixel>0 ? R(d.flySpeed)/pixel : 0,
            R(d.flyDirection.GCPKPHMKLBN),R(d.flyDirection.CGJJEHPPOAN),Stun(d));
    }

    static int Body(int at, PlayerEntity p) {
        PlayerData d=p.playerData;
        int gauge=JOMBNFKIHIC.GIGAKBJGFDI.IKGAIFLLLAG;
        double longest=R(p.chargeMaxDuration), clock=R(d.abilityStateTimer);
        // The game stores chargePower on release. Until then the ability timer holds it.
        bool charging=d.abilityState=="SWING_CHARGE";
        packet[at]=(byte)d.playerState;
        packet[at+1]=(byte)d.hitPauseState;
        packet[at+2]=(byte)((d.onGround ? 1 : 0) | (d.onLeftWall ? 2 : 0) | (d.onRightWall ? 4 : 0) |
            (d.heading==Side.RIGHT ? 8 : 0) | (d.canBeHitByBall ? 16 : 0) |
            (gauge>0 && d.energy>=gauge ? 32 : 0) | (charging ? 64 : 0));
        packet[at+3]=(byte)System.Math.Max(0,System.Math.Min(255,d.extraJumps));
        return Put(at+4,gauge>0 ? (double)d.energy/gauge : 0,
            longest>0 ? (charging ? clock : R(d.chargePower))/longest : 0,clock,Stun(d));
    }

    static bool Cpu(World world, int i) { return world.aiHandler!=null && world.aiHandler.GetAI(i)!=null; }

    static bool FreeForAll(World world, int count) {
        if (count!=MAX || JOMBNFKIHIC.GIGAKBJGFDI.PNJOKAICMNN!=GameMode.FREE_FOR_ALL) return false;
        for (int i=0; i<MAX; i++) {
            if (Cpu(world,i)!=(i>0)) return false;
            for (int j=0; j<i; j++)
                if (players[i].hitableData.team==players[j].hitableData.team) return false;
        }
        return true;
    }

    // A missed answer releases every key. It never replays an old action.
    static void Steer(byte[] reply) {
        missed=reply==null ? System.Math.Min(missed+1,PATIENCE) : 0;
        for (int i=0; i<MAX; i++) held[i]=reply==null ? 0 : reply[4+i];
    }

    public static void Frame(World world, List<Entity> entities, OnlineMode mode) {
        pilot = null;
        driving = false;
        eligible = false;
        if (observe) {
            if (!Sync.isActive || mode!=OnlineMode.HOSTED || !P2P.isHost ||
                P2P.localPeer==null || P2P.localPeer.playerNr!=0 || Sync.RollingBack()) return;
        } else if (Sync.isActive || mode!=OnlineMode.NONE) return;
        Array.Clear(players, 0, MAX);
        int count = 0;
        foreach (Entity e in entities) {
            var p=e as PlayerEntity;
            if (p==null) continue;
            int i=p.playerIndex;
            if (i<0 || i>=MAX || players[i]!=null || p.player==null || p.entityData==null ||
                p.hitableData==null || p.playerData==null) return;
            players[i]=p;
            count++;
        }
        if (count<2 || players[0]==null || Cpu(world,0) ||
            world.ballHandler.balls==null || world.ballHandler.balls.Length==0) return;
        var ball=world.ballHandler.balls[0];
        if (ball==null || ball.entityData==null || ball.hitableData==null || ball.ballData==null) return;
        if (selfplay) {
            if (!FreeForAll(world,count)) { captain=null; return; }
            if (!ReferenceEquals(captain,players[0])) {
                // New match: decide on its first frame, with every key up.
                captain=players[0];
                tick=0;
                Array.Clear(held,0,MAX);
            }
            held.CopyTo(before,0);
        }
        previous=mask;
        if (tick++%3==0) {
            var pos=ball.entityData.GetPositionData();
            int at=Put(HEADER,X(world.stageMin),Y(world.stageMin),X(world.stageMax),Y(world.stageMax),
                X(pos),Y(pos),ball.hitableData.lastHitterIndex,ball.entityData.active ? 1 : 0);
            at=Flight(at,ball);
            for (int i=0; i<MAX; i++) {
                var p=players[i];
                if (p==null) continue;
                pos=p.entityData.GetPositionData();
                packet[at]=(byte)i;
                packet[at+1]=(byte)p.character;
                packet[at+2]=(byte)p.hitableData.team;
                packet[at+3]=(byte)((Cpu(world,i) ? 1 : 0) |
                    (p.entityData.active ? 2 : 0));
                at=Put(at+4,X(pos),Y(pos),F(p.hitableData.hp),
                    p.playerData.stocks,p.playerData.kills,p.playerData.deaths);
                at=Body(at,p);
            }
            byte[] reply=Exchange(0,(byte)count,at,selfplay ? 4+MAX : 5);
            if (selfplay) Steer(reply);
            else mask=reply==null ? -1 : reply[4];
        }
        if (selfplay) eligible=driving=missed<PATIENCE;
        else if (!observe && mask>=0) {
            eligible=true;
            pilot=players[0].player;
        }
    }

    public static void Release() { pilot=null; driving=false; }

    // The CPU brain also turns its fighter in mid-air by itself: pause it while we drive.
    public static bool Driving() { return driving; }
    // The game denies CPUs the special and parry buffers and gives them another smash input.
    // A driven CPU must obey the same keys as a human.
    public static bool Automatic(ALDOKEMAOMB player) { return player.ALBOPCLADGN && !driving; }

    static int Seat(ALDOKEMAOMB player) {
        for (int i=0; i<MAX; i++) if (players[i]!=null && players[i].player==player) return i;
        return -1;
    }

    public static int Input(ALDOKEMAOMB player,int key,bool edge) {
        int now=mask, last=previous;
        if (driving) {
            int seat=Seat(player);
            if (seat<0) return -1;
            now=held[seat];
            last=before[seat];
        } else if (pilot==null || player!=pilot) return -1;
        int bit=key==Key.LEFT?1:key==Key.RIGHT?2:key==Key.UP?4:key==Key.DOWN?8:
            key==Key.JUMP?16:key==Key.SWING?32:key==Key.BUNT?64:key==Key.GRAB?128:0;
        if (bit==0) return -1;
        return (now&bit)!=0 && (!edge || last<0 || (last&bit)==0) ? 1 : 0;
    }

    public static void Results(PostScreen screen) {
        if (eligible && !Multiplayer.Sync.isActive && screen.btRematch.visible) {
            eligible=false;
            captain=null;
            byte[] reply=Exchange(1,0,HEADER,5);
            if (reply!=null && reply[4]==1) screen.btRematch.onClick(0);
        }
    }
}
