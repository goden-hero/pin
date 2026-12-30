# 50 questions for Pin

The test starts with eight questions about Ethernet. The rest cover the network stack, physical media, error control, routing, transport and applications. Each question starts a new conversation with all collections in scope.

## Ethernet

1. What is Ethernet? Explain it by following a frame between two computers on a switched LAN.
2. Why does Ethernet have a minimum frame size?
3. How large can a standard Ethernet frame be, and how much of it is actually payload?
4. What happens when a switch receives a frame for a destination MAC address it has never seen?
5. How does a switch learn which devices are connected to which ports?
6. What does each field in an Ethernet frame do?
7. Why did shared Ethernet use CSMA/CD, and why is it unnecessary on full-duplex switched links?
8. What do the parts of the name 100BASE-T mean?

## Foundations

9. What does each of the seven OSI layers do, starting with the physical layer?
10. How do the layers of the TCP/IP model map to the OSI model?
11. What happens to the headers as a message travels down the protocol stack and back up at the receiver?
12. Why does a network need both MAC addresses and IP addresses?
13. How do transmission delay and propagation delay differ? Which one changes if I double the packet size?

## Physical layer

14. How does noise affect the maximum data rate of a channel according to Shannon's formula?
15. How are bit rate and baud rate related? Give an example from the notes.
16. Why would you choose optical fiber over twisted-pair copper for a long link?
17. Explain how pulse code modulation turns an analog signal into digital data.
18. What's the difference between line coding and modulation?

## Data link

19. What is framing, and how does byte stuffing keep data from being mistaken for a frame boundary?
20. What is a burst error, and how is its length measured?
21. How does the receiver use a CRC to check whether a frame was damaged?
22. If the acknowledgment is lost in Stop-and-Wait ARQ, how does the receiver avoid delivering the same frame twice?
23. When one frame is lost, what gets retransmitted in Go-Back-N compared with Selective Repeat?

## Medium access

24. Why does slotted ALOHA have better throughput than pure ALOHA?
25. How does CSMA/CA reduce the chance of collisions on Wi-Fi?
26. Explain the hidden station problem and how RTS and CTS help.

## Internet layer

27. How does a host use ARP to deliver a packet to another host on its own LAN?
28. If the destination is on another network, whose MAC address goes in the first frame?
29. Walk me through how a new device gets an IPv4 address from a DHCP server.
30. What happens to an IPv4 packet when its time to live reaches zero?
31. Why might an IPv4 datagram need fragmentation, and how does the receiver put the fragments back together?
32. How does NAT let several devices share a single public IP address?
33. What changed in the IPv6 base header compared with IPv4, besides the address size?

## Routing

34. How does a router choose between two matching forwarding table entries with different prefix lengths?
35. What information does a router need to run Dijkstra's algorithm in link-state routing?
36. What causes the count-to-infinity problem in distance-vector routing?
37. Why is BGP used between autonomous systems while OSPF is used inside one?

## Transport

38. How does the TCP three-way handshake work, and what does each message establish?
39. How does a TCP receiver tell the sender how much more data it can accept?
40. What is the difference between flow control and congestion control in TCP?
41. How does the congestion window grow during TCP slow start and congestion avoidance?
42. Why can three duplicate ACKs trigger a TCP retransmission before the timer expires?
43. Why might an application choose UDP over TCP even though packets can be lost?
44. How do port numbers let multiple applications use the network at the same time?
45. How does SCTP multistreaming differ from multihoming?

## Applications

46. How can a TCP server listen for new connections while exchanging data with an existing client?
47. What happens during a DNS lookup when the local DNS server doesn't already know the answer?
48. What is the difference between recursive and iterative DNS queries?
49. How does an email travel from the sender to the recipient, and which part is handled by SMTP?
50. Why does a nonpersistent HTTP connection take more round trips than a persistent one when a page has several objects?
